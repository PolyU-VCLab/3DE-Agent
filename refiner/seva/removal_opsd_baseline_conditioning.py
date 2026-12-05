"""Baseline-SEVA dense removal conditioning for OPSD.

The released SEVA backbone has one concatenated indicator channel.  The
pretrained convention is ``1`` for a conditional frame and ``0`` for an
unconditional frame.  We retain that convention while replacing the first
ten source-frame constants by their dense inverse-hole maps.
"""
from __future__ import annotations

import torch
from einops import repeat

from seva.model_conditioner import SevaConditioner


class BaselineDenseRemovalConditioner(SevaConditioner):
    """Original conditioner with a spatially dense [0, 1] indicator."""

    def forward(self, value_dict):
        # Follow the conditioner module's device instead of hard-coding CUDA.
        # This keeps the exact training path unchanged on GPU while allowing
        # deterministic CPU-side cache/conditioning inspection.
        device = next(self.ae.parameters()).device
        imgs = value_dict["cond_frames"].to(device)
        input_masks = value_dict["cond_frames_mask"].to(device)
        pluckers = value_dict["plucker_coordinate"].to(device)
        indicator = value_dict["indicator_map"].to(device=device, dtype=pluckers.dtype)
        expected = (imgs.shape[0], 1, pluckers.shape[-2], pluckers.shape[-1])
        if tuple(indicator.shape) != expected:
            raise ValueError(f"indicator_map has {tuple(indicator.shape)}, expected {expected}")

        batch, frames = imgs.shape[0] // self.T, self.T
        latents = torch.nn.functional.pad(
            self.ae.encode(imgs[input_masks], self.encoding_t),
            (0, 0, 0, 0, 0, 1),
            value=1.0,
        )
        c_crossattn = self.conditioner(imgs[input_masks])
        c_crossattn = c_crossattn.view(batch, -1, c_crossattn.shape[-1]).mean(1, keepdim=True)
        c_crossattn = repeat(c_crossattn, "b 1 d -> b t d", t=frames).flatten(0, 1)[:, None]
        c_replace = torch.zeros(imgs.shape[0], *latents.shape[1:], device=latents.device, dtype=latents.dtype)
        c_replace[input_masks] = latents

        c = {
            "crossattn": c_crossattn,
            "replace": c_replace,
            "concat": torch.cat([indicator, pluckers], dim=1),
            "dense_vector": pluckers,
        }
        uc = {
            "crossattn": torch.zeros_like(c_crossattn),
            "replace": torch.zeros_like(c_replace),
            "concat": torch.cat([pluckers.new_zeros(expected), pluckers], dim=1),
            "dense_vector": pluckers,
        }
        return c, uc, {"num_frames": self.T}, {
            "c2w": value_dict["c2w"].to(device),
            "K": value_dict["K"].to(device),
            "input_frame_mask": input_masks,
        }
