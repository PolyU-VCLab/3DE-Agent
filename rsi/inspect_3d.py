"""Read-only 3D Gaussian and depth-prediction inspection helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

from .common import ROOT
from .sandbox import run

def uniform_indices(count, k=8):
    if count <= k:
        return list(range(count))
    return sorted({int(round(i * (count - 1) / (k - 1))) for i in range(k)})

def inspect_gaussian(model):
    model = Path(model).resolve()
    checkpoints = [model] if (model.is_file() and model.suffix == '.ply') else sorted(model.glob('point_cloud/iteration_*/point_cloud.ply'),
                         key=lambda p: int(p.parent.name.split('_')[-1]))
    if not checkpoints:
        raise ValueError('Model directory has no Gaussian checkpoint')
    path = checkpoints[-1]
    with path.open('rb') as stream:
        header = b''
        for _ in range(1000):
            line = stream.readline()
            header += line
            if line.strip() == b'end_header':
                break
        else:
            raise ValueError('Malformed PLY header')
    if not header.startswith(b'ply\n'):
        raise ValueError('Not a PLY')
    text = header.decode('ascii')
    count = next(int(x.split()[-1]) for x in text.splitlines() if x.startswith('element vertex '))
    required = ('opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'f_dc_0')
    if count <= 0 or any(not any(line.split()[-1] == name for line in text.splitlines()) for name in required):
        raise ValueError('Final PLY is not a nonempty Gaussian representation')
    return path

def visualize_prediction(prediction_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(prediction_path, allow_pickle=True)
    images = []
    for key in ('depth', 'depths', 'image', 'images'):
        if key in data:
            arr = np.asarray(data[key])
            if arr.ndim == 2:
                arr = arr[None]
            if arr.ndim >= 3:
                for idx in uniform_indices(arr.shape[0], 4):
                    frame = arr[idx]
                    if frame.ndim == 2:
                        lo, hi = np.percentile(frame, [2, 98])
                        norm = np.clip((frame - lo) / max(hi - lo, 1e-6), 0, 1)
                        im = Image.fromarray((norm * 255).astype(np.uint8))
                    else:
                        if frame.max() <= 1.0:
                            frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
                        im = Image.fromarray(frame.astype(np.uint8))
                    p = out / f'{key}_{idx:03d}.png'
                    im.save(p)
                    images.append(str(p))
            break
    return images
