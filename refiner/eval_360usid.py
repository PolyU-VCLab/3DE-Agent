#!/usr/bin/env python3
"""Standalone 360-USID benchmark inference and evaluation for 3DE-Agent Refiner.

Runs multi-view OPSD Refiner inference on the 7 scenes of 360-USID and reports
official object-ROI PSNR (dB) and spatial AlexNet LPIPS both without alignment
(w/o align) and with per-view RGB mean alignment (w/ align).

1. Download Refiner weights & SDXL VAE:
    mkdir -p weights
    huggingface-cli download mutou0308/3DE-Agent_REFINER --local-dir ./weights

2. Prepare 360-USID data (https://huggingface.co/datasets/kkennethwu/360-USID)
   with Stage-1 rough renders arranged under ``--data-root`` as:
    <data-root>/
      <scene>/stage1/          # scene in {carton, cone, cookie, newcone, plant, skateboard, sunflower}
        cameras.json           # {"cameras": {"<view_id>": {"w2c": [[3x4]]}}} (or flat {<view_id>: {"w2c": ...}})
        test_rough_renders/    # <view_id>.png (Stage-1 3DGS renders after foreground removal)
        test_indicator/        # <view_id>.png (white=trusted, black=repair; or fallback to test_edit_roi_mask/)
        test_object_masks/     # <view_id>.png (official 360-USID evaluation ROI masks)
        test_gt/               # <view_id>.png (official 360-USID ground-truth test views)
   (Also accepts ``<data-root>/<scene>_7000/stage1/`` or ``<data-root>/<scene>/``.)

3. Install Refiner dependencies (inside your PyTorch + xFormers environment):
    pip install -r refiner/requirements.txt lpips

4. Run inference + evaluation (single GPU or multi-GPU):
    python refiner/eval_360usid.py \
        --data-root /path/to/360_usid_stage1 \
        --checkpoint ./weights/3DE-Agent_REFINER.ckpt \
        --vae-checkpoint ./weights/sdxl_vae.safetensors \
        --output-dir ./outputs/360_usid_eval \
        --gpus 0,1,2,3
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

REFINER_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = REFINER_DIR / "configs" / "inference.yaml"
DEFAULT_SCENES = ["carton", "cone", "cookie", "newcone", "plant", "skateboard", "sunflower"]

if str(REFINER_DIR) not in sys.path:
    sys.path.insert(0, str(REFINER_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing per-scene Stage-1 bundles (<scene>/stage1, <scene>_7000/stage1, or <scene>).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to 3DE-Agent_REFINER.ckpt.",
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=None,
        help="Path to sdxl_vae.safetensors (overrides OPSD_VAE_CHECKPOINT).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to refiner inference YAML config (default: refiner/configs/inference.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs/360_usid_eval"),
        help="Directory to store repaired views, metrics.json, and metrics.csv.",
    )
    parser.add_argument(
        "--scenes",
        type=str,
        default=",".join(DEFAULT_SCENES),
        help="Comma-separated scene names to evaluate.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="Comma-separated CUDA device IDs for parallel scene inference (e.g. 0,1,2,3).",
    )
    parser.add_argument("--steps", type=int, default=40, help="Euler denoising steps (default: 40).")
    parser.add_argument("--seed", type=int, default=23, help="Base RNG seed (default: 23).")
    parser.add_argument("--eval-only", action="store_true", help="Skip inference and evaluate existing outputs.")
    parser.add_argument("--_worker-index", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_num-workers", type=int, default=1, help=argparse.SUPPRESS)
    return parser.parse_args()


def resolve_stage1_dir(data_root: Path, scene: str) -> Path:
    candidates = [
        data_root / scene / "stage1",
        data_root / f"{scene}_7000" / "stage1",
        data_root / scene,
    ]
    for cand in candidates:
        if (cand / "test_rough_renders").is_dir() and (cand / "test_gt").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate Stage-1 bundle for scene {scene!r} under {data_root}")


def load_cameras(stage1_dir: Path) -> dict[str, dict]:
    cam_path = stage1_dir / "cameras.json"
    if not cam_path.is_file():
        manifest_path = stage1_dir / "stage1_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("camera_metadata"):
                cam_path = Path(manifest["camera_metadata"])
    payload = json.loads(cam_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("cameras"), dict):
        return payload["cameras"]
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Unsupported camera metadata format in {cam_path}")


def list_test_view_ids(stage1_dir: Path) -> list[str]:
    manifest_path = stage1_dir / "stage1_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("test_view_ids", "target_test_view_ids"):
            if isinstance(manifest.get(key), list) and manifest[key]:
                return [str(v) for v in manifest[key]]
    return sorted(p.stem for p in (stage1_dir / "test_rough_renders").glob("*.png"))


def make_test_chunks(test_ids: list[str], chunk_size: int = 10) -> list[dict]:
    if chunk_size != 10:
        raise ValueError("Refiner expects exactly 10 source/target slots per chunk")
    chunks = []
    for start in range(0, len(test_ids), chunk_size):
        valid_targets = test_ids[start:start + chunk_size]
        model_targets = list(valid_targets)
        for cand in test_ids:
            if len(model_targets) == chunk_size:
                break
            if cand not in model_targets:
                model_targets.append(cand)
        while len(model_targets) < chunk_size:
            model_targets.append(valid_targets[0])
        chunks.append({
            "chunk_index": len(chunks),
            "source_view_ids": model_targets,
            "valid_test_view_ids": valid_targets,
            "model_test_view_ids": model_targets,
            "anchor_view_id": model_targets[0],
        })
    return chunks


def load_seva_frame(path: Path, side: int = 576):
    from seva.eval import load_img_and_K, transform_img_and_K
    from seva.geometry import get_default_intrinsics

    image, _ = load_img_and_K(str(path), None, K=None, device="cpu")
    image, _ = transform_img_and_K(image, (side, side), mode="stretch")
    return image, get_default_intrinsics().squeeze(0).float()


def load_indicator(stage1_dir: Path, view_id: str, side: int = 576, latent_side: int = 72):
    import torch
    import torch.nn.functional as F
    from seva.eval import transform_img_and_K

    explicit = stage1_dir / "test_indicator" / f"{view_id}.png"
    if explicit.is_file():
        arr = np.asarray(Image.open(explicit).convert("L"), dtype=np.float32) / 255.0
        cov = torch.from_numpy(arr)[None, None]
        cov, _ = transform_img_and_K(cov, (side, side), mode="stretch")
        return F.interpolate(cov, size=(latent_side, latent_side), mode="area")[0].clamp(0.0, 1.0)
    roi_path = stage1_dir / "test_edit_roi_mask" / f"{view_id}.png"
    arr = np.asarray(Image.open(roi_path).convert("L"), dtype=np.float32) / 255.0
    roi = torch.from_numpy(arr)[None, None]
    roi, _ = transform_img_and_K(roi, (side, side), mode="stretch")
    return F.interpolate(1.0 - roi, size=(latent_side, latent_side), mode="area")[0].clamp(0.0, 1.0)


def run_chunk(
    model,
    stage1_dir: Path,
    cameras: dict[str, dict],
    chunk: dict,
    steps: int,
    seed: int,
    out_views_dir: Path,
) -> None:
    import torch
    from seva.eval import get_value_dict

    source_ids = chunk["source_view_ids"]
    target_ids = chunk["model_test_view_ids"]
    anchor_id = chunk["anchor_view_id"]

    source_paths = [stage1_dir / "test_rough_renders" / f"{v}.png" for v in source_ids]
    anchor_path = stage1_dir / "test_gt" / f"{anchor_id}.png"
    target_paths = [stage1_dir / "test_rough_renders" / f"{v}.png" for v in target_ids]

    paths = source_paths + [anchor_path] + target_paths
    ids = source_ids + [anchor_id] + target_ids

    images, ks, c2ws = [], [], []
    for path, vid in zip(paths, ids):
        img, k = load_seva_frame(path)
        w2c = torch.eye(4, dtype=torch.float32)
        w2c[:3] = torch.tensor(cameras[vid]["w2c"], dtype=torch.float32)
        images.append(img)
        ks.append(k)
        c2ws.append(torch.linalg.inv(w2c)[:3])

    images_t = torch.cat(images)
    ks_t = torch.stack(ks)
    c2ws_t = torch.stack(c2ws)

    value = get_value_dict(
        curr_imgs=images_t,
        curr_imgs_clip=images_t,
        curr_input_frame_indices=list(range(11)),
        curr_c2ws=c2ws_t,
        curr_Ks=ks_t,
        curr_input_camera_indices=list(range(11)),
        all_c2ws=c2ws_t,
        camera_scale=2.0,
    )
    indicator = torch.zeros(21, 1, 72, 72)
    for slot, vid in enumerate(source_ids):
        indicator[slot] = load_indicator(stage1_dir, vid)
    indicator[10] = torch.ones_like(indicator[10])
    value["indicator_map"] = indicator
    value["source_view_mask"] = torch.tensor([1.0] * 10 + [0.0] * 11)[:, None, None, None]

    flat = {k: v.unsqueeze(0).cuda() if torch.is_tensor(v) else v for k, v in value.items()}
    flat = {k: v.flatten(0, 1).contiguous() if torch.is_tensor(v) and v.ndim >= 2 else v for k, v in flat.items()}

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        c, uc, model_inputs, sampler_inputs = model.SEVA_CONDITIONER(flat)
        sigmas = model.sampler.discretization(int(steps), device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(int(seed) + int(chunk["chunk_index"]))
        state = torch.randn((21, 4, 72, 72), device="cuda", dtype=flat["cond_frames"].dtype, generator=generator)
        state = state * torch.sqrt(1.0 + sigmas[0].square())
        one = state.new_ones([state.shape[0]])
        for action in range(int(steps)):
            x0 = model._cfg_denoise(
                model.MODEL, model.DENOISER, state, one * sigmas[action], c, uc, model_inputs, sampler_inputs
            )
            state = model._euler(state, one * sigmas[action], one * sigmas[action + 1], x0)
        decoded = model.SEVA_CONDITIONER.ae.decode(state, model.options["decoding_t"]).float().cpu()

    repaired = decoded[11:21]
    out_views_dir.mkdir(parents=True, exist_ok=True)
    for idx, vid in enumerate(chunk["valid_test_view_ids"]):
        arr = (((repaired[idx].clamp(-1.0, 1.0) + 1.0) / 2.0).permute(1, 2, 0).numpy() * 255.0)
        Image.fromarray(arr.round().clip(0, 255).astype(np.uint8)).save(out_views_dir / f"{vid}.png")

    del flat, decoded, state, c, uc, model_inputs, sampler_inputs
    gc.collect()
    torch.cuda.empty_cache()


def run_worker(args: argparse.Namespace) -> None:
    import torch
    from omegaconf import OmegaConf
    from sgm.util import instantiate_from_config

    if args.vae_checkpoint is not None:
        os.environ["OPSD_VAE_CHECKPOINT"] = str(args.vae_checkpoint.resolve())

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    assigned = scenes[args._worker_index::args._num_workers]
    if not assigned:
        return

    config = OmegaConf.load(args.config)
    config.VERSION_DICT.options.num_steps = int(args.steps)
    config.model.params.load_teacher = False
    config.model.params.pop("ckpt_path", None)

    model = instantiate_from_config(config.model).cuda().eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    missing, extra = model.load_state_dict(state_dict, strict=False)
    if missing or extra:
        raise RuntimeError(f"Checkpoint mismatch: missing={len(missing)}, extra={len(extra)}")
    del ckpt, state_dict

    for scene in assigned:
        t0 = time.time()
        stage1_dir = resolve_stage1_dir(args.data_root, scene)
        cameras = load_cameras(stage1_dir)
        test_ids = list_test_view_ids(stage1_dir)
        chunks = make_test_chunks(test_ids, chunk_size=10)
        out_views_dir = args.output_dir / scene / "repaired_test_views"
        torch.manual_seed(int(args.seed))
        print(f"[worker {args._worker_index}] START {scene}: {len(test_ids)} views, {len(chunks)} chunks", flush=True)
        for chunk in chunks:
            run_chunk(model, stage1_dir, cameras, chunk, args.steps, args.seed, out_views_dir)
        print(f"[worker {args._worker_index}] DONE  {scene} in {time.time() - t0:.1f}s", flush=True)


def evaluate(args: argparse.Namespace) -> None:
    import lpips
    import torch

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = lpips.LPIPS(net="alex", spatial=True).to(device).eval()

    rows = []
    for scene in scenes:
        stage1_dir = resolve_stage1_dir(args.data_root, scene)
        test_ids = list_test_view_ids(stage1_dir)
        pred_dir = args.output_dir / scene / "repaired_test_views"
        raw_psnrs, align_psnrs, raw_lpips, align_lpips = [], [], [], []

        for vid in test_ids:
            gt_im = Image.open(stage1_dir / "test_gt" / f"{vid}.png").convert("RGB")
            size = gt_im.size
            gt = np.asarray(gt_im, dtype=np.float32) / 255.0
            roi = np.asarray(Image.open(stage1_dir / "test_object_masks" / f"{vid}.png").convert("L")) > 127
            if not roi.any():
                continue

            pred_im = Image.open(pred_dir / f"{vid}.png").convert("RGB").resize(size, Image.Resampling.LANCZOS)
            pred = np.asarray(pred_im, dtype=np.float32) / 255.0
            offset = (gt[roi] - pred[roi]).mean(axis=0)
            aligned = np.clip(pred + offset, 0.0, 1.0)

            mse_raw = max(float(np.mean((pred[roi] - gt[roi]) ** 2)), 1e-30)
            mse_align = max(float(np.mean((aligned[roi] - gt[roi]) ** 2)), 1e-30)
            raw_psnrs.append(float(-10.0 * np.log10(mse_raw)))
            align_psnrs.append(float(-10.0 * np.log10(mse_align)))

            with torch.no_grad():
                t_gt = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
                t_pr = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
                t_al = torch.from_numpy(aligned).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
                t_mask = torch.from_numpy(roi.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
                denom = float(t_mask.sum().item())
                raw_lpips.append(float((lpips_fn(t_pr, t_gt) * t_mask).sum().item() / denom))
                align_lpips.append(float((lpips_fn(t_al, t_gt) * t_mask).sum().item() / denom))

        rows.append({
            "scene": scene,
            "views": len(raw_psnrs),
            "wo_align_psnr": float(np.mean(raw_psnrs)),
            "wo_align_lpips": float(np.mean(raw_lpips)),
            "w_align_psnr": float(np.mean(align_psnrs)),
            "w_align_lpips": float(np.mean(align_lpips)),
        })

    avg_row = {
        "scene": "Average",
        "views": sum(r["views"] for r in rows),
        "wo_align_psnr": float(np.mean([r["wo_align_psnr"] for r in rows])),
        "wo_align_lpips": float(np.mean([r["wo_align_lpips"] for r in rows])),
        "w_align_psnr": float(np.mean([r["w_align_psnr"] for r in rows])),
        "w_align_lpips": float(np.mean([r["w_align_lpips"] for r in rows])),
    }
    all_rows = rows + [avg_row]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = args.output_dir / "metrics.json"
    metrics_csv = args.output_dir / "metrics.csv"
    metrics_json.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["scene", "views", "wo_align_psnr", "wo_align_lpips", "w_align_psnr", "w_align_lpips"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n================ 360-USID Evaluation Results ================", flush=True)
    print(f"{'Scene':12s} {'Views':>5s} | {'w/o align (PSNR / LPIPS)':>24s} | {'w/ align (PSNR / LPIPS)':>23s}", flush=True)
    print("-" * 74, flush=True)
    for r in all_rows:
        if r["scene"] == "Average":
            print("-" * 74, flush=True)
        sc = r["scene"]
        vw = r["views"]
        wp, wl = r["wo_align_psnr"], r["wo_align_lpips"]
        ap, al = r["w_align_psnr"], r["w_align_lpips"]
        print(f"{sc:12s} {vw:5d} | {wp:10.2f} / {wl:<11.3f} | {ap:9.2f} / {al:<11.3f}", flush=True)
    print("=" * 74, flush=True)
    print(f"Saved metrics to {metrics_json} and {metrics_csv}", flush=True)


def main() -> None:
    args = parse_args()
    if args._worker_index is not None:
        run_worker(args)
        return

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not args.eval_only:
        base_cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--data-root", str(args.data_root),
            "--checkpoint", str(args.checkpoint),
            "--config", str(args.config),
            "--output-dir", str(args.output_dir),
            "--scenes", args.scenes,
            "--steps", str(args.steps),
            "--seed", str(args.seed),
            "--_num-workers", str(len(gpus)),
        ]
        if args.vae_checkpoint is not None:
            base_cmd += ["--vae-checkpoint", str(args.vae_checkpoint)]

        def _launch(idx: int) -> None:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[idx], PYTHONDONTWRITEBYTECODE="1")
            res = subprocess.run(base_cmd + ["--_worker-index", str(idx)], env=env)
            if res.returncode != 0:
                raise RuntimeError(f"Worker {idx} on GPU {gpus[idx]} failed with exit code {res.returncode}")

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            list(pool.map(_launch, range(len(gpus))))

    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    evaluate(args)


if __name__ == "__main__":
    main()
