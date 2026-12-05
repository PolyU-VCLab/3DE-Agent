"""3DE-Agent Dual-LoRA conditional-only Multi-View Refiner inference engine."""

from __future__ import annotations

import gc

import torch

from seva.model_v19_mmdit_duallora import SGMWrapper as DualLoRAPSGMWrapper
from seva.utils_v19_mmdit_duallora import load_model as load_dual_lora_model
from seva.modules.autoencoder import AutoEncoder
from seva.modules.conditioner import CLIPConditioner
from seva.removal_opsd_baseline_conditioning import BaselineDenseRemovalConditioner
from seva.removal_opsd_v2_allgtx0_epsweight_engine import (
    RemovalOPSDV2AllGTx0EpsWeightEngine,
)


class DualLoRADenseRemovalConditioner(BaselineDenseRemovalConditioner):
    """Dense-removal conditioner carrying the dual-LoRA frame mask."""

    def forward(self, value_dict):
        c, uc, model_inputs, sampler_inputs = super().forward(value_dict)
        source_mask = value_dict.get("source_view_mask")
        if source_mask is None:
            raise KeyError("dual-LoRA conditioning requires source_view_mask")
        frame_count = value_dict["cond_frames"].shape[0]
        if source_mask.numel() != frame_count:
            raise ValueError(
                "source_view_mask/frame mismatch: "
                f"{source_mask.numel()} values for {frame_count} frames"
            )
        source_mask = source_mask.to(
            device=value_dict["cond_frames"].device,
            dtype=value_dict["plucker_coordinate"].dtype,
        ).reshape(frame_count, 1, 1, 1)
        model_inputs = dict(model_inputs)
        model_inputs["source_view_mask"] = source_mask
        return c, uc, model_inputs, sampler_inputs


class RemovalOPSDV2AllGTx0EpsWeightNoSampleLast8DualLoRAOnlyCEngine(
    RemovalOPSDV2AllGTx0EpsWeightEngine
):
    """Dual-LoRA conditional-only (CFG-free) Multi-View Refiner for inference."""

    def __init__(
        self,
        gt_state_start_action: int = 12,
        dual_lora_rank: int = 8,
        tail_microbatch_size: int = 1,
        **kwargs,
    ):
        # ``main.py --weights_only_resume`` injects the checkpoint path into
        # ``model.params.ckpt_path``.  The parent SEVA constructor loads that
        # path before this subclass has replaced its ordinary backbone with
        # the dual-LoRA backbone, which silently drops all 1,944 adapter keys
        # (the old resume log reported them as ``unexpected``).  Hold the path
        # back and load it only after the dual-LoRA module is installed.
        resume_ckpt = kwargs.pop("ckpt_path", None)
        # The all-GT parent explicitly disables teacher construction.
        super().__init__(**kwargs)
        self.gt_state_start_action = int(gt_state_start_action)
        self.dual_lora_rank = int(dual_lora_rank)
        self.tail_microbatch_size = int(tail_microbatch_size)
        if not 0 < self.gt_state_start_action < self.opsd_rollout_steps:
            raise ValueError(
                "gt_state_start_action must split the rollout: "
                f"got {self.gt_state_start_action} for {self.opsd_rollout_steps} actions"
            )
        if self.opsd_rollout_steps != 20 or self.gt_state_start_action != 12:
            raise ValueError("this experiment is fixed to 20 actions with a 12/8 split")
        if self.tail_microbatch_size < 1 or self.tail_microbatch_size > 8:
            raise ValueError("tail_microbatch_size must be in [1, 8]")

        old_model = self.MODEL
        self.MODEL = DualLoRAPSGMWrapper(
            load_dual_lora_model(device="cpu", verbose=True, lora_rank=self.dual_lora_rank)
        ).to(torch.float32)
        del old_model
        gc.collect()

        if resume_ckpt is not None:
            checkpoint = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
            state_dict = checkpoint.get("state_dict", checkpoint)
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    "dual-LoRA weights-only resume does not match the installed "
                    f"backbone: missing={len(missing)}, unexpected={len(unexpected)}; "
                    f"first_missing={missing[:5]}, first_unexpected={unexpected[:5]}"
                )
            print(f"Loaded dual-LoRA weights-only checkpoint after backbone swap: {resume_ckpt}")

        adapter_params = sum(
            p.numel()
            for name, p in self.MODEL.named_parameters()
            if "lora_A" in name or "lora_B" in name
        )
        trainable_params = sum(p.numel() for p in self.MODEL.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.MODEL.parameters())
        print(
            "Loaded 3DE-Agent Dual-LoRA Refiner for conditional-only inference: "
            f"rank={self.dual_lora_rank}, adapters={adapter_params:,}, "
            f"total={total_params:,}; cfg=1.0 (CFG-free)"
        )

    def _init_seva_conditioner(self):
        ae, clip = AutoEncoder(chunk_size=1).eval(), CLIPConditioner().eval()
        for module in (ae, clip):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.SEVA_CONDITIONER = DualLoRADenseRemovalConditioner(
            ae, clip, self.VERSION_DICT, self.options["encoding_t"]
        )

    def _cfg_denoise(
        self, model, denoiser, x, sigma, c, uc, model_inputs, sampler_inputs
    ):
        # Student is strictly conditional-only.  Keeping this signature
        # preserves the callback/engine contract while avoiding any UC forward.
        return denoiser(model, x, sigma, c, **model_inputs)


