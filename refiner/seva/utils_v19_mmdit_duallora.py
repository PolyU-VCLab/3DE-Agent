"""Pretrained SEVA loader for the dedicated dual-LoRA ablation."""

import os

import safetensors.torch
import torch
from huggingface_hub import hf_hub_download

from seva.model_v19_mmdit_duallora import Seva, SevaParams


def load_model(
    pretrained_model_name_or_path: str = "stabilityai/stable-virtual-camera",
    weight_name: str = "model.safetensors",
    device: str | torch.device = "cuda",
    verbose: bool = False,
    lora_rank: int = 8,
) -> Seva:
    if os.path.isdir(pretrained_model_name_or_path):
        weight_path = os.path.join(pretrained_model_name_or_path, weight_name)
    else:
        weight_path = hf_hub_download(repo_id=pretrained_model_name_or_path, filename=weight_name)
        hf_hub_download(repo_id=pretrained_model_name_or_path, filename="config.yaml")

    state_dict = safetensors.torch.load_file(weight_path, device=str(device))
    model = Seva(SevaParams(lora_rank=int(lora_rank))).to(torch.bfloat16)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if verbose:
        print(f"Dual-LoRA pretrained load: {len(missing)} missing adapter keys, {len(unexpected)} unexpected keys")
        if unexpected:
            print("Unexpected keys:", unexpected[:20])
    return model.to(device)
