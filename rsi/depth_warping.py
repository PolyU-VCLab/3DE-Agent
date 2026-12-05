"""Camera-z depth reprojection; no depth inference or image completion."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def warp(a, out):
    cameras = json.loads(Path(a['cameras']).read_text())
    source = cameras[Path(a['source_view']).stem]
    target = cameras[Path(a['target_view']).stem]
    width, height = int(source['width']), int(source['height'])
    target_width, target_height = int(target['width']), int(target['height'])
    image = np.asarray(Image.open(a['image']).convert('RGB'))
    depth = np.load(a['depth'], allow_pickle=False)
    if image.shape != (height, width, 3) or depth.shape != (height, width):
        raise ValueError('Source image and depth must match the source camera raster')
    valid = np.isfinite(depth) & (depth > 0)
    if 'mask' in a:
        mask = np.asarray(Image.open(a['mask']).convert('L'))
        if mask.shape != depth.shape:
            raise ValueError('Source mask must match the source camera raster')
        valid &= mask > 127
    y, x = np.nonzero(valid)
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(np.asarray(source['intrinsic'], dtype=float)).T
    source_xyz = rays * depth[y, x, None]
    source_c2w = np.linalg.inv(np.asarray(source['world_to_camera'], dtype=float))
    target_w2c = np.asarray(target['world_to_camera'], dtype=float)
    world = source_xyz @ source_c2w[:3, :3].T + source_c2w[:3, 3]
    target_xyz = world @ target_w2c[:3, :3].T + target_w2c[:3, 3]
    z = target_xyz[:, 2]
    projected = target_xyz @ np.asarray(target['intrinsic'], dtype=float).T
    visible = np.isfinite(projected).all(axis=1) & np.isfinite(z) & (z > 1e-8)
    projected, z, colors = projected[visible], z[visible], image[y[visible], x[visible]]
    u = np.rint(projected[:, 0] / z).astype(np.int64)
    v = np.rint(projected[:, 1] / z).astype(np.int64)
    inside = (u >= 0) & (u < target_width) & (v >= 0) & (v < target_height)
    u, v, z, colors = u[inside], v[inside], z[inside], colors[inside]
    if 'target_depth' in a:
        target_depth = np.load(a['target_depth'], allow_pickle=False)
        if target_depth.shape != (target_height, target_width):
            raise ValueError('Target depth must match the target camera raster')
        known = target_depth[v, u]
        visible = ~np.isfinite(known) | (known <= 0) | (z <= known * 1.03)
        u, v, z, colors = u[visible], v[visible], z[visible], colors[visible]
    flat = v * target_width + u
    order = np.lexsort((z, flat))
    flat, z, colors = flat[order], z[order], colors[order]
    first = np.r_[True, flat[1:] != flat[:-1]] if len(flat) else np.zeros(0, dtype=bool)
    flat, z, colors = flat[first], z[first], colors[first]
    rgb = np.zeros((target_height * target_width, 3), dtype=np.uint8)
    coverage = np.zeros(target_height * target_width, dtype=np.uint8)
    warped_depth = np.full(target_height * target_width, np.nan, dtype=np.float32)
    rgb[flat], coverage[flat], warped_depth[flat] = colors, 255, z
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image_path, mask_path, depth_path = out/'warped.png', out/'coverage.png', out/'depth.npy'
    Image.fromarray(rgb.reshape(target_height, target_width, 3)).save(image_path)
    Image.fromarray(coverage.reshape(target_height, target_width)).save(mask_path)
    np.save(depth_path, warped_depth.reshape(target_height, target_width))
    return {'warped_image':str(image_path), 'coverage_mask':str(mask_path),
            'depth':str(depth_path), 'images':[str(image_path), str(mask_path)],
            'coverage_pixels':int(len(flat)), 'depth_convention':'target camera Z'}
