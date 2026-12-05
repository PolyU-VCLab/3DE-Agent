"""OPSD removal training on the released, checkpoint-stable SEVA backbone."""
from __future__ import annotations

from contextlib import contextmanager
import os
import torch
import torch.distributed as dist

from seva.model import SGMWrapper
from seva.model_conditioner import SevaConditioner
from seva.model_engine import SevaEngine
from seva.modules.autoencoder import AutoEncoder
from seva.modules.conditioner import CLIPConditioner
from seva.removal_opsd_baseline_conditioning import BaselineDenseRemovalConditioner
from seva.sampling import DiscreteDenoiser, to_d
from seva.utils import load_model
from sgm.util import append_dims


class RemovalOPSDBaselineEngine(SevaEngine):
    """Student: coarse sources + dense hole map. Teacher: clean GT sources."""

    def __init__(
        self,
        teacher_model_path: str = "stabilityai/stable-virtual-camera",
        opsd_rollout_steps: int = 8,
        teacher_cfg: float = 2.0,
        teacher_cfg_min: float = 1.2,
        load_teacher: bool = True,
        # Present in the inherited v15 project config but irrelevant when the
        # student itself is the released baseline backbone.
        baseline_denoiser_config=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if opsd_rollout_steps < 2:
            raise ValueError("opsd_rollout_steps must be at least 2")
        self.opsd_rollout_steps = int(opsd_rollout_steps)
        self.teacher_cfg = float(teacher_cfg)
        self.teacher_cfg_min = float(teacher_cfg_min)
        if float(self.options["cfg"]) != self.teacher_cfg or float(self.options["cfg_min"]) != self.teacher_cfg_min:
            raise ValueError("student and teacher CFG parameters must match")

        # Teacher state is only needed by ``shared_step``.  Avoid constructing
        # a second 1.3B model for sampling/evaluation of the student.
        if load_teacher:
            teacher = SGMWrapper(load_model(teacher_model_path, device="cpu", verbose=True).eval()).to(torch.float32)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            # Do not register frozen teacher/conditioner into student checkpoints.
            self.__dict__["_opsd_teacher_model"] = teacher
            self.__dict__["_opsd_teacher_conditioner"] = SevaConditioner(
                self.SEVA_CONDITIONER.ae, self.SEVA_CONDITIONER.conditioner,
                self.VERSION_DICT, self.options["encoding_t"],
            ).eval()
            self.__dict__["_opsd_teacher_ready"] = False
            self.teacher_denoiser = DiscreteDenoiser(
                discretization_config={"target": "seva.sampling.DDPMDiscretization"}, num_idx=1000, device="cuda"
            )
        else:
            self.__dict__["_opsd_teacher_model"] = None
            self.__dict__["_opsd_teacher_conditioner"] = None
            self.__dict__["_opsd_teacher_ready"] = True
            self.teacher_denoiser = None

    def _init_seva_conditioner(self):
        ae, clip = AutoEncoder(chunk_size=1).eval(), CLIPConditioner().eval()
        for module in (ae, clip):
            for p in module.parameters():
                p.requires_grad_(False)
        self.SEVA_CONDITIONER = BaselineDenseRemovalConditioner(
            ae, clip, self.VERSION_DICT, self.options["encoding_t"]
        )

    @property
    def opsd_teacher_model(self):
        return self.__dict__["_opsd_teacher_model"]

    @property
    def opsd_teacher_conditioner(self):
        return self.__dict__["_opsd_teacher_conditioner"]

    def on_fit_start(self):
        super().on_fit_start()
        if not self.__dict__["_opsd_teacher_ready"]:
            self.opsd_teacher_model.to(self.device).eval()
            self.__dict__["_opsd_teacher_ready"] = True

    def _rollout_index(self) -> int:
        # ``torch.randint`` excludes its upper bound.  Sampling only up to
        # ``steps - 1`` previously selected 0..6 for an 8-step schedule and
        # silently left the terminal sigma_7 -> 0 student action without any
        # OPSD supervision.  That action is nevertheless used at inference,
        # so normal parameter updates could degrade its detail substantially.
        index = torch.randint(0, self.opsd_rollout_steps, (1,), device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(index, src=0)
        return int(index.item())

    @staticmethod
    @contextmanager
    def _xformers_checkpoint_compat():
        """Compatibility hook retained for a stable call site.

        Temporal reshaping now sits outside the native non-reentrant
        checkpoint, so no global checkpoint override is needed.
        """
        yield

    def _cfg_denoise(self, model, denoiser, x, sigma, c, uc, model_inputs, sampler_inputs):
        # Do not concatenate UC/C into a 42-frame transformer call.  PyTorch
        # 2.5 non-reentrant checkpointing mis-replays that doubled temporal
        # batch in SEVA's xFormers blocks.  Two ordinary 21-frame forwards
        # followed by the unchanged guider are exactly the same CFG equation.
        # Unlike reentrant checkpoints, native non-reentrant checkpoints are
        # safe for the two ordinary DDP forward graphs.
        # During the student loss, retain only the C branch graph.  Building
        # two checkpointed backward graphs through this released UNet triggers
        # the PyTorch 2.5 xFormers replay bug; the forward prediction below is
        # still the exact same CFG prediction.  In no-grad rollout/teacher
        # calls both branches are naturally no-grad.
        uc_before_c = os.environ.get("SEVA_OPSD_UC_BEFORE_C", "0") == "1"
        if uc_before_c:
            # CFG is commutative with respect to evaluating its two branches.
            # This probes whether a subsequent no-grad call mutates legacy
            # reentrant checkpoint state before C's backward replay.
            with torch.no_grad():
                pred_uc = denoiser(model, x, sigma, uc, **model_inputs)
            with self._xformers_checkpoint_compat():
                pred_c = denoiser(model, x, sigma, c, **model_inputs)
        else:
            with self._xformers_checkpoint_compat():
                pred_c = denoiser(model, x, sigma, c, **model_inputs)
            with torch.no_grad():
                pred_uc = denoiser(model, x, sigma, uc, **model_inputs)
        prediction = torch.cat([pred_uc, pred_c], dim=0)
        return self.sampler.guider(prediction, sigma, self.teacher_cfg, **sampler_inputs)

    @staticmethod
    def _euler(x, sigma, next_sigma, denoised):
        return x + append_dims(next_sigma - sigma, x.ndim) * to_d(x, sigma, denoised)

    def _ddp_zero_gradient_links(self, loss: torch.Tensor) -> torch.Tensor:
        """Make the DDP parameter-use set invariant without changing OPSD.

        The sampled rollout index changes which SEVA paths have non-zero
        derivatives.  DDP static-graph mode is invalid for that changing set.
        A scalar zero link makes every *trainable* student parameter part of
        every loss graph; its numerical gradient and the OPSD objective are
        unchanged.
        """
        zero_links = [
            parameter.reshape(-1)[0] * 0.0
            for parameter in self.parameters()
            if parameter.requires_grad
        ]
        return loss + torch.stack(zero_links).sum()

    def shared_step(self, batch):
        for key in ("cond_frames", "teacher_cond_frames", "cond_frames_mask", "plucker_coordinate", "c2w", "K", "camera_mask", "indicator_map"):
            batch[key] = batch[key].flatten(start_dim=0, end_dim=1).contiguous()

        sc, suc, smi, ssi = self.SEVA_CONDITIONER(batch)
        teacher_batch = dict(batch)
        teacher_batch["cond_frames"] = batch["teacher_cond_frames"]
        with torch.no_grad():
            tc, tuc, tmi, tsi = self.opsd_teacher_conditioner(teacher_batch)

        frames = self.VERSION_DICT["T"]
        batch_size = batch["cond_frames"].shape[0] // frames
        shape = (batch_size * frames, self.VERSION_DICT["C"], self.VERSION_DICT["H"] // self.VERSION_DICT["f"], self.VERSION_DICT["W"] // self.VERSION_DICT["f"])
        rollout_index = self._rollout_index()
        sigmas = self.sampler.discretization(self.opsd_rollout_steps, device=self.device)
        x = torch.randn(shape, device=self.device, dtype=batch["cond_frames"].dtype)
        x = x * torch.sqrt(1.0 + sigmas[0].square())
        s_in = x.new_ones([x.shape[0]])

        with torch.no_grad():
            for step in range(rollout_index):
                pred = self._cfg_denoise(self.MODEL, self.DENOISER, x, s_in * sigmas[step], sc, suc, smi, ssi)
                x = self._euler(x, s_in * sigmas[step], s_in * sigmas[step + 1], pred)
        x = x.detach()
        sigma, next_sigma = s_in * sigmas[rollout_index], s_in * sigmas[rollout_index + 1]

        with torch.no_grad():
            teacher_pred = self._cfg_denoise(self.opsd_teacher_model, self.teacher_denoiser, x, sigma, tc, tuc, tmi, tsi)
            teacher_next = self._euler(x, sigma, next_sigma, teacher_pred).detach()
        student_pred = self._cfg_denoise(self.MODEL, self.DENOISER, x, sigma, sc, suc, smi, ssi)
        student_next = self._euler(x, sigma, next_sigma, student_pred)
        target_mask = ~ssi["input_frame_mask"]
        loss = (student_next[target_mask] - teacher_next[target_mask]).square().mean()
        loss = self._ddp_zero_gradient_links(loss)
        self.log("opsd/loss", loss, on_step=True, prog_bar=True, sync_dist=True)
        self.log("opsd/rollout_index", float(rollout_index), on_step=True, sync_dist=True)
        return loss
