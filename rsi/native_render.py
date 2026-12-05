#!/usr/bin/env python3
"""Render RGB and camera-z depth from a trained 3DGS at named training cameras."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def gaussian_sh_degree(checkpoint: Path) -> int:
    """Read the stored SH layout without loading the potentially huge PLY payload."""
    rest = []
    in_vertex = False
    with Path(checkpoint).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Not a PLY file')
        for _ in range(10000):
            line = stream.readline()
            if not line:
                raise ValueError('Incomplete PLY header')
            fields = line.decode('ascii').strip().split()
            if not fields:
                continue
            if fields[0] == 'element':
                in_vertex = len(fields) > 1 and fields[1] == 'vertex'
            elif fields[0] == 'property' and in_vertex and fields[-1].startswith('f_rest_'):
                try:
                    rest.append(int(fields[-1][len('f_rest_'):]))
                except ValueError as exc:
                    raise ValueError('Invalid Gaussian SH property name') from exc
            elif fields[0] == 'end_header':
                break
        else:
            raise ValueError('PLY header exceeds expected size')
    if sorted(rest) != list(range(len(rest))) or len(rest) % 3:
        raise ValueError('Invalid Gaussian SH property layout')
    coefficients = len(rest) // 3 + 1
    root = math.isqrt(coefficients)
    if root * root != coefficients or root > 5:
        raise ValueError('Unsupported Gaussian SH degree')
    return root - 1


def focal_to_fov(focal: float, pixels: int) -> float:
    return 2.0 * math.atan(float(pixels) / (2.0 * float(focal)))


def depth_from_accumulated_inverse(inverse_depth: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    """Convert alpha-composited inverse depth to opacity-normalized camera-Z.

    A pixel containing multiple depths yields an opacity-weighted harmonic mean,
    not a nearest-surface depth. Low-opacity or multimodal pixels can be uncertain.
    """
    inverse_depth = np.asarray(inverse_depth, dtype=np.float32)
    opacity = np.asarray(opacity, dtype=np.float32)
    if inverse_depth.shape != opacity.shape:
        raise ValueError('Inverse depth and opacity must have identical shapes')
    result = np.full(inverse_depth.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(inverse_depth) & np.isfinite(opacity) & (inverse_depth > 1e-8) & (opacity > 1e-8)
    np.divide(opacity, inverse_depth, out=result, where=valid)
    return result


def normalized_camera(entry: dict, resolution: int, fov_scale: float = 1.) -> dict:
    """Resize the longest edge, preserving the camera's image aspect ratio."""
    width, height = int(entry['width']), int(entry['height'])
    if min(width, height, resolution) <= 0 or fov_scale <= 0:
        raise ValueError('Camera dimensions, resolution and FOV scale must be positive')
    scale = resolution / max(width, height)
    out_w, out_h = max(1, round(width*scale)), max(1, round(height*scale))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.asarray(entry['rotation'], dtype=np.float64)
    c2w[:3, 3] = np.asarray(entry['position'], dtype=np.float64)
    return {
        'width': out_w, 'height': out_h,
        'intrinsic': [[float(entry['fx'])*out_w/width/fov_scale, 0., float(entry.get('cx', width/2.))*out_w/width],
                      [0., float(entry['fy'])*out_h/height/fov_scale, float(entry.get('cy', height/2.))*out_h/height],
                      [0., 0., 1.]],
        'world_to_camera': np.linalg.inv(c2w).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--gaussian-model", type=Path, required=True)
    parser.add_argument("--gaussian-repo", type=Path, required=True)
    parser.add_argument("--camera-json", type=Path, required=True)
    parser.add_argument("--view", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=518,
                        help="Output longest edge in pixels; preserve source camera aspect ratio")
    parser.add_argument("--rgb-only", action="store_true", help="Skip depth files for presentation renders")
    parser.add_argument("--png-compress-level", type=int, choices=range(10), default=1,
                        help="Lossless PNG compression; level 1 favors rendering throughput")
    parser.add_argument("--cpu-threads", type=int, default=1,
                        help="CPU tensor threads; GPU rendering does not need a large CPU thread pool")
    parser.add_argument(
        "--fov-scale",
        type=float,
        default=1.0,
        help=(
            "Multiply the camera field-of-view in tangent space by dividing focal "
            "length by this value. Values above 1 add composition margin while "
            "preserving camera center and orientation."
        ),
    )
    parser.add_argument(
        "--background-rgb",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("R", "G", "B"),
        help="Renderer background color in linear [0,1] RGB; defaults to black.",
    )
    args = parser.parse_args()
    if args.resolution <= 0:
        parser.error('--resolution must be positive')
    if args.cpu_threads <= 0:
        parser.error('--cpu-threads must be positive')
    if args.fov_scale <= 0.0:
        parser.error("--fov-scale must be positive")
    if any(channel < 0.0 or channel > 1.0 for channel in args.background_rgb):
        parser.error("--background-rgb values must be in [0,1]")

    sys.path.insert(0, str(args.gaussian_repo.resolve()))
    import torch
    torch.set_num_threads(args.cpu_threads)
    from argparse import ArgumentParser
    from arguments import PipelineParams
    from gaussian_renderer import GaussianModel, render
    from scene.cameras import Camera

    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian depth rendering requires CUDA")
    entries = json.loads(args.camera_json.read_text(encoding="utf-8"))
    by_stem = {Path(entry["img_name"]).stem: entry for entry in entries}
    requested = [Path(name).stem for name in args.view]
    missing = [name for name in requested if name not in by_stem]
    if missing:
        raise KeyError(f"Cameras absent from Gaussian cameras.json: {missing}")

    checkpoints = sorted(
        args.gaussian_model.glob("point_cloud/iteration_*/point_cloud.ply"),
        key=lambda path: int(path.parent.name.rsplit("_", 1)[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No Gaussian checkpoint under {args.gaussian_model}")
    checkpoint = checkpoints[-1]
    gaussians = GaussianModel(gaussian_sh_degree(checkpoint))
    gaussians.load_ply(str(checkpoint))
    pipeline_parser = ArgumentParser(add_help=False)
    pipe = PipelineParams(pipeline_parser).extract(pipeline_parser.parse_args([]))
    background = torch.tensor(args.background_rgb, dtype=torch.float32, device="cuda")

    output = args.output.resolve()
    rgb_dir, depth_dir = output / "rgb", output / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=False)
    depth_dir.mkdir(parents=True, exist_ok=False)
    all_camera_output = {stem: normalized_camera(entry, args.resolution, args.fov_scale)
                         for stem, entry in by_stem.items()}
    (output / "all_cameras.json").write_text(
        json.dumps(all_camera_output, indent=2) + "\n", encoding="utf-8"
    )
    camera_output: dict[str, dict] = {}
    for index, stem in enumerate(requested):
        entry = by_stem[stem]
        normalized = all_camera_output[stem]
        w2c = np.asarray(normalized["world_to_camera"], dtype=np.float64)
        width, height = int(entry["width"]), int(entry["height"])
        image_size = (normalized['width'], normalized['height'])
        blank = Image.new('RGB', image_size, (0, 0, 0))
        camera = Camera(
            resolution=image_size,
            colmap_id=int(entry.get("id", index)),
            R=w2c[:3, :3].T,
            T=w2c[:3, 3],
            FoVx=focal_to_fov(float(entry["fx"]) / args.fov_scale, width),
            FoVy=focal_to_fov(float(entry["fy"]) / args.fov_scale, height),
            depth_params=None,
            image=blank,
            invdepthmap=None,
            image_name=stem,
            uid=index,
            data_device="cuda",
        )
        # Preserve off-center principal points when undoing an image crop.
        # Camera stores the projection transposed (row-vector convention).
        k = normalized['intrinsic']
        camera.projection_matrix[2, 0] = 2.0*k[0][2]/image_size[0] - 1.0
        camera.projection_matrix[2, 1] = 2.0*k[1][2]/image_size[1] - 1.0
        camera.full_proj_transform = camera.world_view_transform.unsqueeze(0).bmm(
            camera.projection_matrix.unsqueeze(0)).squeeze(0)
        with torch.no_grad():
            rendered = render(camera, gaussians, pipe, background, separate_sh=False)
        rgb = (
            rendered["render"].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) * 255
        ).astype(np.uint8)
        Image.fromarray(rgb).save(rgb_dir / f"{stem}.png", compress_level=args.png_compress_level)
        if not args.rgb_only:
            inverse_depth = rendered["depth"].detach().float().cpu().numpy().reshape(image_size[1], image_size[0])
            # The rasterizer accumulates sum(weight / camera_z), without dividing
            # by total foreground weight. Render that weight independently on black.
            with torch.no_grad():
                opacity_render = render(camera, gaussians, pipe, torch.zeros_like(background),
                                        separate_sh=False, override_color=torch.ones_like(gaussians.get_xyz))
            opacity = opacity_render['render'][0].detach().float().cpu().numpy()
            depth = depth_from_accumulated_inverse(inverse_depth, opacity)
            np.save(depth_dir / f"{stem}.npy", depth)
        camera_output[stem] = normalized

    report = {
        "checkpoint": str(checkpoint.resolve()),
        "resolution": args.resolution,
        "resolution_policy": "longest_edge_preserve_camera_aspect",
        "depth_method": "opacity-normalized composited inverse camera-Z; harmonic mean, not nearest-surface depth",
        "fov_scale": args.fov_scale,
        "cpu_threads": torch.get_num_threads(),
        "png_compress_level": args.png_compress_level,
        "views": requested,
        "cameras": camera_output,
    }
    (output / "render_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
