import math
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, Union
import time
import pytorch_lightning as pl
from PIL import Image
import torch
import os
from omegaconf import ListConfig, OmegaConf
from safetensors.torch import load_file as load_safetensors
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import random
import deepspeed
from torchvision.utils import save_image
import wandb
import copy
import numpy as np
from sgm.modules import UNCONDITIONAL_CONFIG
from sgm.modules.autoencoding.temporal_ae import VideoDecoder
from sgm.modules.diffusionmodules.wrappers import OPENAIUNETWRAPPER
from sgm.modules.ema import LitEma
from sgm.util import (default, disabled_train, get_obj_from_str, append_dims,
                    instantiate_from_config, log_txt_as_img)
from pytorch_lightning.utilities import rank_zero_only
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from seva.ssim_psnr import calculate_ssim_pt, calculate_psnr_pt
from seva.eval import (
    IS_TORCH_NIGHTLY,
    compute_relative_inds,
    create_transforms_simple,
    infer_prior_inds,
    infer_prior_stats,
    run_one_scene,
)
from seva.geometry import (
    generate_interpolated_path,
    generate_spiral_path,
    get_arc_horizontal_w2cs,
    get_default_intrinsics,
    get_lookat,
    get_preset_pose_fov,
)
from seva.model import SGMWrapper
from seva.modules.autoencoder import AutoEncoder
from seva.modules.conditioner import CLIPConditioner
from seva.sampling import DDPMDiscretization, DiscreteDenoiser
from seva.utils import load_model
from seva.model_conditioner import SevaConditioner
from seva.eval import create_samplers
from peft import get_peft_model, LoraConfig



class SevaEngine(pl.LightningModule):
    def __init__(
        self,
        VERSION_DICT,
        network_config,
        denoiser_config,
        first_stage_config,
        sigma_sampler_config,
        loss_weighting_config,
        offset_noise_level=0.0,
        loss_type="l2",
        ucg_rate=0.0,
        conditioner_config: Union[None, Dict, ListConfig, OmegaConf] = None,
        sampler_config: Union[None, Dict, ListConfig, OmegaConf] = None,
        optimizer_config: Union[None, Dict, ListConfig, OmegaConf] = None,
        scheduler_config: Union[None, Dict, ListConfig, OmegaConf] = None,
        loss_fn_config: Union[None, Dict, ListConfig, OmegaConf] = None,
        network_wrapper: Union[None, str] = None,
        ckpt_path: Union[None, str] = None,
        use_ema: bool = False,
        ema_decay_rate: float = 0.9999,
        scale_factor: float = 1.0,
        disable_first_stage_autocast=False,
        input_key: str = "cond_frames",
        log_keys: Union[List, None] = None,
        no_cond_log: bool = False,
        compile_model: bool = False,
        en_and_decode_n_samples_a_time: Optional[int] = None,
        inference_save_dir: Optional[str] = None,
    ):
        super().__init__()

        self.ucg_rate = ucg_rate
        self.MODEL = SGMWrapper(load_model(device="cpu", verbose=True)).to(torch.float32)

        # for name, param in self.MODEL.named_parameters():
        #     if not name.__contains__('condition_sourceview_module'):
        #         param.requires_grad = False
        

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # bfloat16 is supported on Ampere GPUs (Compute Capability 8.0+) 
        # Initialize the model and load the pretrained weights.
        # This will automatically download the model weights the first time it's run, which may take a while.


        self.DISCRETIZATION = DDPMDiscretization()
        self.DENOISER = instantiate_from_config(denoiser_config)
        self.VERSION_DICT = VERSION_DICT
        self.options = self.VERSION_DICT["options"]
        self._init_seva_conditioner()
        # self._init_vggt()
        self.sigma_sampler = instantiate_from_config(sigma_sampler_config)
        self.loss_weighting = instantiate_from_config(loss_weighting_config)
        self.offset_noise_level = offset_noise_level    
        self.loss_type = loss_type
        self.sampler = create_samplers(
                self.options["guider_types"],
                self.DENOISER.discretization,
                [self.VERSION_DICT['T']],
                self.options["num_steps"],
                self.options["cfg_min"],
                abort_event=None,
            )[0]
        #############

        self.log_keys = log_keys
        self.input_key = input_key
        self.optimizer_config = default(
            optimizer_config, {"target": "torch.optim.AdamW"}
        )

        self.scheduler_config = scheduler_config
        self._init_first_stage(first_stage_config)

        # self.loss_fn = (
        #     instantiate_from_config(loss_fn_config)
        #     if loss_fn_config is not None
        #     else None
        # )

        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self.model, decay=ema_decay_rate)
            print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        self.scale_factor = scale_factor
        self.disable_first_stage_autocast = disable_first_stage_autocast
        self.no_cond_log = no_cond_log

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

        self.en_and_decode_n_samples_a_time = en_and_decode_n_samples_a_time
        
        # 保存inference_save_dir参数
        self.inference_save_dir = inference_save_dir

    def init_from_ckpt(
        self,
        path: str,
    ) -> None:
        if path.endswith("ckpt"):
            sd = torch.load(path, map_location="cpu")["state_dict"]
        elif path.endswith("safetensors"):
            sd = load_safetensors(path)
        else:
            raise NotImplementedError

        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(
            f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys"
        )
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
        if len(unexpected) > 0:
            print(f"Unexpected Keys: {unexpected}")

    def _init_first_stage(self, config):
        model = instantiate_from_config(config).eval()
        model.train = disabled_train
        model = instantiate_from_config(config)
        for param in model.parameters():
            param.requires_grad = False
        self.first_stage_model = model

    def _init_vggt(self):
        vggt = VGGT.from_pretrained("facebook/VGGT-1B").eval()
        vggt.train = disabled_train
        for param in vggt.parameters():
            param.requires_grad = False
        self.vggt = vggt

    def _init_seva_conditioner(self):
        AE = AutoEncoder(chunk_size=1).eval()
        CONDITIONER = CLIPConditioner().eval()
        for param in AE.parameters():
            param.requires_grad = False
        for param in CONDITIONER.parameters():
            param.requires_grad = False
        self.SEVA_CONDITIONER = SevaConditioner(AE, CONDITIONER, self.VERSION_DICT, self.options["encoding_t"])
        

    def get_input(self, batch):
        # assuming unified data format, dataloader returns a dict.
        # image tensors should be scaled to -1 ... 1 and in bchw format
        return batch[self.input_key].contiguous()

    # @torch.no_grad()
    def decode_first_stage(self, z):
        # z = 1.0 / self.scale_factor * z
        n_samples = default(self.en_and_decode_n_samples_a_time, z.shape[0])

        n_rounds = math.ceil(z.shape[0] / n_samples)
        all_out = []
        # with torch.autocast("cuda", enabled=not self.disable_first_stage_autocast):
        for n in range(n_rounds):
            if isinstance(self.first_stage_model.decoder, VideoDecoder):
                kwargs = {"timesteps": len(z[n * n_samples : (n + 1) * n_samples])}
            else:
                kwargs = {}
            # out = self.first_stage_model.decode(
            #     z[n * n_samples : (n + 1) * n_samples], **kwargs
            # )
            out = deepspeed.checkpointing.checkpoint(self.SEVA_CONDITIONER.ae.decode,
                z[n * n_samples : (n + 1) * n_samples], self.options["decoding_t"]
            )
            all_out.append(out)
        out = torch.cat(all_out, dim=0)
        return out

    @torch.no_grad()
    def encode_first_stage(self, x):
        n_samples = default(self.en_and_decode_n_samples_a_time, x.shape[0])
        n_rounds = math.ceil(x.shape[0] / n_samples)
        all_out = []
        # with torch.autocast("cuda", enabled=not self.disable_first_stage_autocast):
        for n in range(n_rounds):
            out = self.SEVA_CONDITIONER.ae.encode(
                    x[n * n_samples : (n + 1) * n_samples], self.options["encoding_t"]
                    )
            all_out.append(out)
        z = torch.cat(all_out, dim=0)
        # z = self.scale_factor * z
        return z

    def forward(self, x_target, x_target_latent, batch):
        '''
        x_target: input rgb (bs*f, 3, h, w) all visible views
        x_target_latent: input latent (bs*f, 5, h, w) target latent
        batch: Dict, used to obtain conditioning
        return: loss, loss_dict
        '''
        bs, num_f = x_target_latent.shape[0]//self.VERSION_DICT['T'], self.VERSION_DICT['T']
        c, uc, additional_model_inputs, additional_sampler_inputs = self.SEVA_CONDITIONER(batch)
        c = uc if self.training and random.random() < self.ucg_rate else c # unconditional guidance
        sigmas = self.sigma_sampler.get_singlestep_sigma(bs).unsqueeze(1).repeat(1, num_f).flatten().to(x_target_latent)
        noise = torch.randn_like(x_target_latent)
        if self.offset_noise_level > 0.0:
            offset_shape = (
                (x_target_latent.shape[0], 1, x_target_latent.shape[2])
                if self.n_frames is not None
                else (x_target_latent.shape[0], x_target_latent.shape[1])
            )
            noise = noise + self.offset_noise_level * append_dims(
                torch.randn(offset_shape, device=x_target_latent.device),
                x_target_latent.ndim,
            )
        sigmas_bc = append_dims(sigmas, x_target_latent.ndim)
        noised_input = self.get_noised_input(sigmas_bc, noise, x_target_latent)

        model_output = self.DENOISER(
            self.MODEL, noised_input, sigmas, c, **additional_model_inputs
        )

        # original generative loss  
        
        w = append_dims(self.loss_weighting(sigmas), x_target_latent.ndim)
        w *= self.loss_reweighting
        w[batch['cond_frames_mask']] = 0
        loss = self.get_loss(model_output, x_target_latent, w)
        loss_mean = loss.mean()
        return loss_mean



    def get_loss(self, model_output, target, w):
        if self.loss_type == "l2":
            return torch.mean(
                (w * (model_output - target) ** 2).reshape(target.shape[0], -1), 1
            )
        elif self.loss_type == "l1":
            return torch.mean(
                (w * (model_output - target).abs()).reshape(target.shape[0], -1), 1
            )
        elif self.loss_type == "lpips":
            loss = self.lpips(model_output, target).reshape(-1)
            return loss
        else:
            raise NotImplementedError(f"Unknown loss type {self.loss_type}")
        
    def get_noised_input(
        self, sigmas_bc: torch.Tensor, noise: torch.Tensor, input: torch.Tensor
    ) -> torch.Tensor:
        noised_input = input + noise * sigmas_bc
        return noised_input
    
    def shared_step(self, batch: Dict) -> Any:
        # with torch.inference_mode():
        for key in ["cond_frames", "cond_frames_mask", "plucker_coordinate", "c2w", "K", "camera_mask"]:
            batch[key] = batch[key].flatten(start_dim=0, end_dim=1).contiguous()
        x_target = self.get_input(batch)
        x_target_latent = self.encode_first_stage(x_target)
        
        batch["global_step"] = self.global_step
        loss = self(x_target, x_target_latent, batch)
        torch.cuda.empty_cache()
        return loss

    def validation_step(self, batch, batch_idx):
        print('validation step')
        return 0

    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch)

        self.logger.log_metrics({'loss': loss,
                                'global_step': self.global_step,
                                'lr': self.optimizers().param_groups[0]["lr"] if self.scheduler_config is not None else 0,
                                })
        
        # self.log_dict(
        #     {'loss': loss}, prog_bar=True, logger=True, on_step=True, on_epoch=False
        # )

        self.log(
            "global_step",
            self.global_step,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=False,
        )
    
        if self.scheduler_config is not None:
            lr = self.optimizers().param_groups[0]["lr"]
            self.log(
                "lr_abs", lr, prog_bar=True, logger=True, on_step=True, on_epoch=False
            )
        return loss


    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        #  当前batch的['cond_frame_mask']包含了source view，在zeroshot时应该去除 ===================
        source_mask_2d = (batch['source_view_mask'].squeeze(-1).squeeze(-1).squeeze(-1) == 1)
        batch['cond_frames_mask'] = batch['cond_frames_mask'] & (~source_mask_2d)
        # ================================================================
        log = dict()
        # 使用传入的inference_save_dir参数，如果没有则使用默认值
        base_save_dir = self.inference_save_dir or self.VERSION_DICT["options"].get("test_save_dir", "temp_v15_MultiviewCFG_uc_no_sourceview_result")
        save_dir = f"{base_save_dir}/{batch['edit_type'][0]}/{batch['scene_name'][0]}_cfg_{self.options['cfg_min']}_{self.options['cfg']}"
        os.makedirs(save_dir, exist_ok=True)
        print(f"--- [Rank {self.global_rank}] Running test_step for batch {batch_idx}, outputs will be in '{save_dir}' ---")
        
        # 核心修正：确保所有操作都在 inference_mode 和 autocast 上下文中
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            # =================================================================
            # ## 🏛️ Test 1: Original Order Inputs
            # =================================================================
            print("\n>>> Starting Test 1: Original Input Order <<<")
            
            # --- 1.1: Setup for Original Order ---
            original_batch = copy.deepcopy(batch)
            bs, num_f = 1, self.VERSION_DICT['T']
            
            for key in ["cond_frames", "cond_frames_mask", "plucker_coordinate", "c2w", "K", "camera_mask", "source_view_mask"]:
                original_batch[key] = original_batch[key][0:bs].flatten(start_dim=0, end_dim=1).contiguous()
            x_target = self.get_input(original_batch)
            x_target_latent = self.SEVA_CONDITIONER.ae.encode(x_target, self.options["encoding_t"])
            c, uc, additional_model_inputs, additional_sampler_inputs = self.SEVA_CONDITIONER(original_batch)

            save_image(x_target, os.path.join(save_dir, "0_target_original.png"))

            # # --- 1.2: Denoising Analysis (Original Order) ---
            # print("\n--- 1.2: Denoising Analysis (Original Order) ---")
            # noise = torch.randn_like(x_target_latent)
            # test_sigma_indices = [0, 200, 400, 600, 800, 999]
            
            # for sigma_idx in test_sigma_indices:
            #     test_sigma = self.sigma_sampler.sigmas[sigma_idx]
            #     sigmas_for_denoise = torch.full((bs * num_f,), test_sigma, device=self.device)
            #     sigmas_bc = append_dims(sigmas_for_denoise, x_target_latent.ndim)
            #     noised_input = self.get_noised_input(sigmas_bc, noise, x_target_latent)

            #     # Denoise with conditioning (c)
            #     denoised_c = self.DENOISER(self.MODEL, noised_input, sigmas_for_denoise, c, 
            #                                **additional_model_inputs)
            #     denoised_c_rgb = self.SEVA_CONDITIONER.ae.decode(denoised_c, self.options["decoding_t"])
            #     save_image((denoised_c_rgb.clamp(-1, 1) + 1) / 2, os.path.join(save_dir, f"1_denoised_original_sigma_{test_sigma:.2f}_C.png"))

            #     # Denoise without conditioning (uc)
            #     denoised_uc = self.DENOISER(self.MODEL, noised_input, sigmas_for_denoise, uc, 
            #                                 **additional_model_inputs)
            #     denoised_uc_rgb = self.SEVA_CONDITIONER.ae.decode(denoised_uc, self.options["decoding_t"])
            #     save_image((denoised_uc_rgb.clamp(-1, 1) + 1) / 2, os.path.join(save_dir, f"1_denoised_original_sigma_{test_sigma:.2f}_UC.png"))
            
            # print("Denoising analysis for original order complete.")

            # --- 1.3: Full Sampling (Original Order) ---
            print("\n--- 1.3: Full Sampling (Original Order) ---")
            shape = (bs * num_f, self.VERSION_DICT["C"], self.VERSION_DICT["H"] // self.VERSION_DICT["f"], self.VERSION_DICT["W"] // self.VERSION_DICT["f"])
            initial_noise = torch.randn(shape, device=self.device)
            
            samples_z, intermediate_z = self.sampler(
                lambda _input, _sigma, _c: self.DENOISER(self.MODEL, _input, _sigma, _c, 
                                                         **additional_model_inputs),
                initial_noise.clone(),
                cond=c,
                uc=uc,  # 使用独立的uc以确保CFG生效
                # 还原所有缺失的参数
                scale=(self.options["cfg"][0] if isinstance(self.options["cfg"], (list, tuple)) else self.options["cfg"]),
                verbose=True,
                return_intermediate=True,
                **additional_sampler_inputs
            )
            samples_rgb = self.SEVA_CONDITIONER.ae.decode(samples_z, self.options["decoding_t"])
            
            # 保存每张图像，使用batch中提供的文件名
            out_name = os.path.join(save_dir, f"sampled_original_scale_cfgmin_{self.options['cfg_min']}_cfgmax_{self.options['cfg']}.png")
            image_names = batch.get('image_names', None)
            if image_names is not None:
                # image_names可能是[[...]]或[...]，取首个元素列表
                names_list = image_names[0] if isinstance(image_names[0], list) else image_names
                for i in range(samples_rgb.shape[0]):
                    
                    if i < len(names_list):
                        raw = names_list[i]
                        # tuple/list: prefer first str/bytes element, else use first element
                        if isinstance(raw, (list, tuple)):
                            raw = next((e for e in raw if isinstance(e, (str, bytes))), raw[0])
                        if isinstance(raw, bytes):
                            raw = raw.decode('utf-8', errors='ignore')
                        if hasattr(raw, '__fspath__'):
                            raw = os.fspath(raw)
                        raw = str(raw)
                        # 使用basename再去扩展名，保持简洁
                        base_name = os.path.splitext(os.path.basename(raw))[0]
                        save_image((samples_rgb[i:i+1].clamp(-1, 1) + 1) / 2,
                                   os.path.join(save_dir, f"{base_name}.png"))
                    else:
                        save_image((samples_rgb[i:i+1].clamp(-1, 1) + 1) / 2,
                                   out_name.replace('.png', f'_view{i:02d}.png'))
            else:
                # 如果没有提供文件名，使用索引
                [save_image((samples_rgb[i:i+1].clamp(-1, 1) + 1) / 2, 
                          out_name.replace('.png', f'_view{i:02d}.png')) for i in range(samples_rgb.shape[0])]
            
            samples_rgb = F.interpolate((samples_rgb.clamp(-1, 1) + 1) / 2, scale_factor=0.5, mode='bilinear', align_corners=False)
            save_image(samples_rgb, out_name)
            print("Full sampling for original order complete.")

            return
            # =================================================================
            # ## 🔄 Test 2: Reversed Order Inputs
            # =================================================================
            print("\n>>> Starting Test 2: Reversed Input Order <<<")

            # --- 2.1: Setup for Reversed Order ---
            reversed_batch = copy.deepcopy(original_batch)
            _source_view = reversed_batch['cond_frames'][:10].clone()
            _target_view = reversed_batch['cond_frames'][11:].clone()
            reversed_batch['cond_frames'] = torch.cat([_target_view, _source_view[:1], _source_view], dim=0).contiguous()
            
            x_target_rev = self.get_input(reversed_batch)
            x_target_latent_rev = self.SEVA_CONDITIONER.ae.encode(x_target_rev, self.options["encoding_t"])
            c_rev, uc_rev, additional_model_inputs_rev, additional_sampler_inputs_rev = self.SEVA_CONDITIONER(reversed_batch)
            
            save_image((x_target_rev.clamp(-1, 1) + 1) / 2, os.path.join(save_dir, "3_target_reversed.png"))

            # --- 2.2: Denoising Analysis (Reversed Order) ---
            print("\n--- 2.2: Denoising Analysis (Reversed Order) ---")
            noise_rev = torch.randn_like(x_target_latent_rev)

            for sigma_idx in test_sigma_indices:
                test_sigma = self.sigma_sampler.sigmas[sigma_idx]
                sigmas_for_denoise = torch.full((bs * num_f,), test_sigma, device=self.device)
                sigmas_bc = append_dims(sigmas_for_denoise, x_target_latent_rev.ndim)
                noised_input = self.get_noised_input(sigmas_bc, noise_rev, x_target_latent_rev)
                
                denoised_c = self.DENOISER(self.MODEL, noised_input, sigmas_for_denoise, c_rev, 
                                           **additional_model_inputs_rev)
                denoised_c_rgb = self.SEVA_CONDITIONER.ae.decode(denoised_c, self.options["decoding_t"])
                save_image((denoised_c_rgb.clamp(-1, 1) + 1) / 2, os.path.join(save_dir, f"4_denoised_reversed_sigma_{test_sigma:.2f}_C.png"))

            print("Denoising analysis for reversed order complete.")
            
            # --- 2.3: Full Sampling (Reversed Order) ---
            print("\n--- 2.3: Full Sampling (Reversed Order) ---")
            initial_noise_rev = torch.randn(shape, device=self.device)

            samples_z_rev, _ = self.sampler(
                lambda _input, _sigma, _c: self.DENOISER(self.MODEL, _input, _sigma, _c, 
                                                         **additional_model_inputs_rev),
                initial_noise_rev.clone(),
                cond=c_rev,
                uc=uc_rev,
                # 同样还原所有缺失的参数
                scale=(self.options["cfg"][0] if isinstance(self.options["cfg"], (list, tuple)) else self.options["cfg"]),
                verbose=True,
                return_intermediate=True,
                **additional_sampler_inputs_rev
            )
            samples_rgb_rev = self.SEVA_CONDITIONER.ae.decode(samples_z_rev, self.options["decoding_t"])
            save_image((samples_rgb_rev.clamp(-1, 1) + 1) / 2, os.path.join(save_dir, "5_sampled_reversed.png"))
            print("Full sampling for reversed order complete.")

        print(f"\n--- test_step for batch {batch_idx} finished. ---")
        return log



    def on_train_start(self, *args, **kwargs):
        if self.sampler is None:
            raise ValueError("Sampler and loss function need to be set for training.")

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self.model)

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.model.parameters())
            self.model_ema.copy_to(self.model)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.model.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def instantiate_optimizer_from_config(self, params, lr, cfg):
        return get_obj_from_str(cfg["target"])(
            params, lr=lr, **cfg.get("params", dict())
        )

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.MODEL.parameters())
        opt = self.instantiate_optimizer_from_config(params, lr, self.optimizer_config)
        if self.scheduler_config is not None:
            scheduler = instantiate_from_config(self.scheduler_config)
            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    "scheduler": LambdaLR(opt, lr_lambda=scheduler.schedule),
                    "interval": "step",
                    "frequency": 1,
                }
            ]
            return [opt], scheduler
        return opt

    @torch.no_grad()
    def sample(
        self,
        cond: Dict,
        uc: Union[Dict, None] = None,
        batch_size: int = 16,
        shape: Union[None, Tuple, List] = None,
        **kwargs,
    ):
        randn = torch.randn(batch_size, *shape).to(self.device)

        denoiser = lambda input, sigma, c: self.denoiser(
            self.model, input, sigma, c, **kwargs
        )
        samples = self.sampler(denoiser, randn, cond, uc=uc)
        return samples

    @torch.no_grad()
    def log_conditionings(self, batch: Dict, n: int) -> Dict:
        """
        Defines heuristics to log different conditionings.
        These can be lists of strings (text-to-image), tensors, ints, ...
        """
        image_h, image_w = batch[self.input_key].shape[2:]
        log = dict()

        for embedder in self.conditioner.embedders:
            if (
                (self.log_keys is None) or (embedder.input_key in self.log_keys)
            ) and not self.no_cond_log:
                x = batch[embedder.input_key][:n]
                if isinstance(x, torch.Tensor):
                    if x.dim() == 1:
                        # class-conditional, convert integer to string
                        x = [str(x[i].item()) for i in range(x.shape[0])]
                        xc = log_txt_as_img((image_h, image_w), x, size=image_h // 4)
                    elif x.dim() == 2:
                        # size and crop cond and the like
                        x = [
                            "x".join([str(xx) for xx in x[i].tolist()])
                            for i in range(x.shape[0])
                        ]
                        xc = log_txt_as_img((image_h, image_w), x, size=image_h // 20)
                    else:
                        raise NotImplementedError()
                elif isinstance(x, (List, ListConfig)):
                    if isinstance(x[0], str):
                        # strings
                        xc = log_txt_as_img((image_h, image_w), x, size=image_h // 20)
                    else:
                        raise NotImplementedError()
                else:
                    raise NotImplementedError()
                log[embedder.input_key] = xc
        return log


    @rank_zero_only
    @torch.no_grad()
    def log_images(
        self,
        batch: Dict,
        N: int = 8,
        sample: bool = True,
        ucg_keys: List[str] = None,
        **kwargs,
    ) -> Dict:

        # single step v2
        log = dict()
        for key in ["cond_frames", "cond_frames_mask", "plucker_coordinate", "c2w", "K", "camera_mask"]:
            batch[key] = batch[key].flatten(start_dim=0, end_dim=1)

        bs, num_f = batch['cond_frames'].shape[0]//self.VERSION_DICT['T'], self.VERSION_DICT['T']
        x_target = self.get_input(batch)
        x_target_latent = self.encode_first_stage(x_target)

        log["target"] = x_target
        batch["global_step"] = self.global_step
        c, uc, additional_model_inputs, additional_sampler_inputs = self.SEVA_CONDITIONER(batch)
        
        sigmas = self.sigma_sampler.get_singlestep_sigma(bs).unsqueeze(1).repeat(1, num_f).flatten().to(x_target_latent)
        noise = torch.randn_like(x_target_latent)
        if self.offset_noise_level > 0.0:
            offset_shape = (
                (x_target_latent.shape[0], 1, x_target_latent.shape[2])
                if self.n_frames is not None
                else (x_target_latent.shape[0], x_target_latent.shape[1])
            )
            noise = noise + self.offset_noise_level * append_dims(
                torch.randn(offset_shape, device=x_target_latent.device),
                x_target_latent.ndim,
            )
            
        sigmas_bc = append_dims(sigmas, x_target_latent.ndim)
        noised_input = self.get_noised_input(sigmas_bc, noise, x_target_latent)

        model_output = self.DENOISER(
            self.MODEL, noised_input, sigmas, c, **additional_model_inputs
        )

        samples_singlepass = self.SEVA_CONDITIONER.ae.decode(model_output, self.options["decoding_t"])
        log["samples"] = samples_singlepass
        
        x_pred_psnr = calculate_psnr_pt(samples_singlepass.clamp(-1, 1)/2 + 0.5, x_target/2 + 0.5, 0).mean().cpu().numpy()
        x_pred_ssim = calculate_ssim_pt(samples_singlepass.clamp(-1, 1)/2 + 0.5, x_target/2 + 0.5, 0).mean().cpu().numpy()
        self.logger.log_metrics({'psnr': x_pred_psnr,
                                'ssim': x_pred_ssim,
                                })
        
        del model_output
        torch.cuda.empty_cache()

        return log
