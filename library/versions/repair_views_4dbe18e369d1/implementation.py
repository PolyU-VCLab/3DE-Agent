"""End-to-End 3DGS Multi-View Refiner (Render -> OPSD Refiner -> Local 3DGS Finetune).

Supports both:
1) End-to-end 3DGS mode (when `model` is provided): automatically renders registered views,
   builds per-view repair indicators (from `indicators` or 3D `repair_bounds`), runs the
   Multi-View Diffusion Refiner (`ctx.native('repair_views', ...)`), locally finetunes only
   the repair-region Gaussians (keeping untouched Gaussians byte-exact), and returns a
   ready-to-use refined 3DGS `model` plus verification preview images.
2) Legacy 2D image mode (when `images` + `indicators` are provided without `model`):
   directly invokes `ctx.native('repair_views', arguments)`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LOCAL_FINETUNE_WORKER = r"""
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

cfg = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, cfg["gaussian_repo"])
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from gaussian_renderer import render


def find_latest_ply(model_dir: Path) -> Path:
    if model_dir.is_file() and model_dir.suffix == ".ply":
        return model_dir
    cands = sorted(
        model_dir.glob("point_cloud/iteration_*/point_cloud.ply"),
        key=lambda p: int(p.parent.name.split("_")[-1]),
    )
    if not cands:
        raise FileNotFoundError(f"No point_cloud.ply found under {model_dir}")
    return cands[-1]


def build_minicam(entry, W, H):
    R_c2w = np.asarray(entry["rotation"], dtype=np.float32)
    pos = np.asarray(entry["position"], dtype=np.float32)
    # 3DGS getWorld2View2 expects R = R_c2w (transposed internally) and t = -R_c2w.T @ pos
    t_w2c = (-R_c2w.T @ pos).astype(np.float32)
    fx = float(entry["fx"]) * (W / float(entry["width"]))
    fy = float(entry["fy"]) * (H / float(entry["height"]))
    fovx = 2.0 * math.atan(W / (2.0 * fx))
    fovy = 2.0 * math.atan(H / (2.0 * fy))
    w2v = torch.tensor(getWorld2View2(R_c2w, t_w2c), dtype=torch.float32, device="cuda").transpose(0, 1)
    proj = getProjectionMatrix(0.01, 100.0, fovx, fovy).transpose(0, 1).cuda()
    full_proj = w2v.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return MiniCam(W, H, fovy, fovx, 0.01, 100.0, w2v, full_proj)


def main():
    root = Path(cfg["_root"])
    src_ply = find_latest_ply(Path(cfg["model"]))
    cams_list = json.loads(Path(cfg["cameras"]).read_text())
    by_stem = {Path(c["img_name"]).stem: c for c in cams_list}

    gs = GaussianModel(3)
    gs.load_ply(str(src_ply))

    # Load refined target images and repair masks (1.0 = repair region, 0.0 = untouched)
    views_data = []
    for img_p, ind_p in zip(cfg["refined_images"], cfg["indicators"]):
        stem = Path(img_p).stem
        if stem not in by_stem:
            continue
        im = Image.open(img_p).convert("RGB")
        W, H = im.size
        gt = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).cuda()
        ind = Image.open(ind_p).convert("L").resize((W, H), Image.Resampling.NEAREST)
        # Black (<128) = repair region
        rmask = torch.from_numpy((np.asarray(ind) < 128).astype(np.float32)).unsqueeze(0).cuda()
        cam = build_minicam(by_stem[stem], W, H)
        views_data.append((stem, cam, gt, rmask, by_stem[stem], W, H))

    if not views_data:
        raise RuntimeError("No matching views for local 3DGS finetuning")

    # Determine which Gaussians are trainable (inside repair_bounds OR projecting into repair mask)
    xyz = gs._xyz.detach()
    N_orig = xyz.shape[0]
    active = torch.zeros(N_orig, dtype=torch.bool, device="cuda")

    repair_bounds = cfg.get("repair_bounds")
    seed_pts_path = cfg.get("seed_points_npy")
    if repair_bounds is not None:
        lo = torch.tensor(repair_bounds[0], dtype=torch.float32, device="cuda")
        hi = torch.tensor(repair_bounds[1], dtype=torch.float32, device="cuda")
        pad = 0.08 * (hi - lo).clamp(min=0.02)
        in_box = ((xyz >= (lo - pad)) & (xyz <= (hi + pad))).all(dim=1)
        active |= in_box

    n_seed = int(cfg.get("seed_gaussians", 4500))
    seed_lo = seed_hi = None
    if n_seed > 0 and (seed_pts_path and Path(seed_pts_path).exists() or repair_bounds is not None):
        rng = torch.Generator(device="cuda").manual_seed(int(cfg.get("seed", 0)))
        if seed_pts_path and Path(seed_pts_path).exists():
            pts_np = np.load(seed_pts_path).astype(np.float32)
            idx = torch.randint(0, len(pts_np), (n_seed,), generator=rng, device="cuda").cpu().numpy()
            base_xyz = torch.from_numpy(pts_np[idx]).cuda()
            span = float(np.linalg.norm(pts_np.max(axis=0) - pts_np.min(axis=0))) if len(pts_np) > 1 else 0.3
            jitter = max(0.001, min(0.005, span * 0.004))
            seed_xyz = base_xyz + torch.randn((n_seed, 3), generator=rng, device="cuda") * jitter
            init_scale = math.log(max(1e-4, span * 0.007))
            seed_lo = torch.from_numpy(pts_np.min(axis=0)).cuda()
            seed_hi = torch.from_numpy(pts_np.max(axis=0)).cuda()
        else:
            lo = torch.tensor(repair_bounds[0], dtype=torch.float32, device="cuda")
            hi = torch.tensor(repair_bounds[1], dtype=torch.float32, device="cuda")
            seed_xyz = lo + torch.rand((n_seed, 3), generator=rng, device="cuda") * (hi - lo)
            box_diag = float(torch.norm(hi - lo).item())
            init_scale = math.log(max(1e-4, box_diag * 0.012))
            seed_lo, seed_hi = lo, hi

        # Color-initialize each seeded Gaussian directly from the clean reference_view projection
        _, _, gt0, m0, entry0, W0, H0 = views_data[0]
        if m0.sum() > 10:
            mean_rgb = (gt0 * m0).sum(dim=(1, 2)) / m0.sum().clamp(min=1.0)
        else:
            mean_rgb = torch.tensor([0.5, 0.5, 0.5], device="cuda")
        seed_rgb = mean_rgb.view(1, 3).expand(n_seed, 3).clone()
        R0 = torch.tensor(entry0["rotation"], dtype=torch.float32, device="cuda")
        pos0 = torch.tensor(entry0["position"], dtype=torch.float32, device="cuda")
        fx0 = float(entry0["fx"]) * (W0 / float(entry0["width"]))
        fy0 = float(entry0["fy"]) * (H0 / float(entry0["height"]))
        pc0 = (seed_xyz - pos0) @ R0
        z0 = pc0[:, 2]
        u0 = (pc0[:, 0] / z0.clamp(min=1e-4)) * fx0 + W0 * 0.5
        v0 = (pc0[:, 1] / z0.clamp(min=1e-4)) * fy0 + H0 * 0.5
        ok0 = (z0 > 0.05) & (u0 >= 0) & (u0 < W0 - 1) & (v0 >= 0) & (v0 < H0 - 1)
        if ok0.any():
            seed_rgb[ok0] = gt0[:, v0[ok0].long(), u0[ok0].long()].transpose(0, 1)

        C0 = 0.28209479177387814
        dc_val = ((seed_rgb - 0.5) / C0).unsqueeze(1).contiguous()
        f_rest = torch.zeros((n_seed, gs._features_rest.shape[1], 3), dtype=torch.float32, device="cuda")
        sc = torch.full((n_seed, 3), init_scale, dtype=torch.float32, device="cuda")
        rot = torch.zeros((n_seed, 4), dtype=torch.float32, device="cuda")
        rot[:, 0] = 1.0
        opac = torch.full((n_seed, 1), 0.0, dtype=torch.float32, device="cuda")

        gs._xyz = torch.nn.Parameter(torch.cat([gs._xyz.detach(), seed_xyz], dim=0))
        gs._features_dc = torch.nn.Parameter(torch.cat([gs._features_dc.detach(), dc_val], dim=0))
        gs._features_rest = torch.nn.Parameter(torch.cat([gs._features_rest.detach(), f_rest], dim=0))
        gs._scaling = torch.nn.Parameter(torch.cat([gs._scaling.detach(), sc], dim=0))
        gs._rotation = torch.nn.Parameter(torch.cat([gs._rotation.detach(), rot], dim=0))
        gs._opacity = torch.nn.Parameter(torch.cat([gs._opacity.detach(), opac], dim=0))
        active = torch.cat([active, torch.ones(n_seed, dtype=torch.bool, device="cuda")], dim=0)

    # Also mark existing Gaussians projecting into the repair mask in >=2 views (or >=1 if <4 views)
    hits = torch.zeros(gs._xyz.shape[0], dtype=torch.int32, device="cuda")
    pts = gs._xyz.detach()
    for _, _, _, rmask, entry, W, H in views_data:
        R_c2w = torch.tensor(entry["rotation"], dtype=torch.float32, device="cuda")
        pos = torch.tensor(entry["position"], dtype=torch.float32, device="cuda")
        fx = float(entry["fx"]) * (W / float(entry["width"]))
        fy = float(entry["fy"]) * (H / float(entry["height"]))
        pc = (pts - pos) @ R_c2w
        z = pc[:, 2]
        u = (pc[:, 0] / z.clamp(min=1e-4)) * fx + W * 0.5
        v = (pc[:, 1] / z.clamp(min=1e-4)) * fy + H * 0.5
        valid = (z > 0.05) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        vi = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if vi.numel() > 0:
            ui = u[vi].long()
            vv = v[vi].long()
            in_m = rmask[0, vv, ui] > 0.5
            hits[vi[in_m]] += 1
    min_hits = 2 if len(views_data) >= 4 else 1
    active |= (hits >= min_hits)

    # Save frozen snapshot of untouched Gaussians to guarantee exact preservation
    frozen_mask = ~active
    orig_xyz = gs._xyz.detach().clone()
    orig_fdc = gs._features_dc.detach().clone()
    orig_frest = gs._features_rest.detach().clone()
    orig_sc = gs._scaling.detach().clone()
    orig_rot = gs._rotation.detach().clone()
    orig_opac = gs._opacity.detach().clone()

    # Gently damp opacity of residual original debris Gaussians strictly inside the repaired 3D volume
    # so newly seeded surface Gaussians converge cleanly without smoky/floating haze.
    if seed_lo is not None and seed_hi is not None and N_orig > 0:
        with torch.no_grad():
            pad_d = 0.06
            orig_pts = gs._xyz.detach()[:N_orig]
            in_vol = ((orig_pts >= (seed_lo - pad_d)) & (orig_pts <= (seed_hi + pad_d))).all(dim=1)
            debris_hits = max(3, len(views_data) // 3)
            debris = in_vol & (hits[:N_orig] >= debris_hits) & active[:N_orig]
            if debris.any():
                gs._opacity.data[:N_orig][debris] = torch.minimum(
                    gs._opacity.data[:N_orig][debris],
                    torch.full_like(gs._opacity.data[:N_orig][debris], -2.0),
                )

    opt = torch.optim.Adam([
        {"params": [gs._xyz], "lr": 2.0e-4},
        {"params": [gs._features_dc], "lr": 8.0e-3},
        {"params": [gs._features_rest], "lr": 4.0e-4},
        {"params": [gs._opacity], "lr": 4.5e-2},
        {"params": [gs._scaling], "lr": 5.0e-3},
        {"params": [gs._rotation], "lr": 1.5e-3},
    ])

    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    iters = int(cfg.get("iterations", 1200))
    n_views = len(views_data)
    active_f = active.float()

    for it in range(iters):
        _, cam, gt, rmask, _, _, _ = views_data[it % n_views]
        opt.zero_grad(set_to_none=True)
        out = render(cam, gs, pipe, bg)["render"].clamp(0.0, 1.0)
        # Weight repair region strongly (6x) + keep outside context anchored (1x)
        weight = 1.0 + 5.0 * rmask
        loss_l1 = (torch.abs(out - gt) * weight).mean()
        # Subtle spatial smoothness / edge consistency inside repair mask
        gx_o = out[:, :, 1:] - out[:, :, :-1]
        gx_g = gt[:, :, 1:] - gt[:, :, :-1]
        gy_o = out[:, 1:, :] - out[:, :-1, :]
        gy_g = gt[:, 1:, :] - gt[:, :-1, :]
        loss_grad = (
            (torch.abs(gx_o - gx_g) * rmask[:, :, 1:]).mean()
            + (torch.abs(gy_o - gy_g) * rmask[:, 1:, :]).mean()
        )
        loss = loss_l1 + 0.25 * loss_grad
        loss.backward()
        with torch.no_grad():
            for p in (gs._xyz, gs._features_dc, gs._features_rest, gs._opacity, gs._scaling, gs._rotation):
                if p.grad is not None:
                    p.grad[frozen_mask] = 0.0
        opt.step()

    # Restore untouched rows bit-for-bit
    with torch.no_grad():
        gs._xyz.data[frozen_mask] = orig_xyz[frozen_mask]
        gs._features_dc.data[frozen_mask] = orig_fdc[frozen_mask]
        gs._features_rest.data[frozen_mask] = orig_frest[frozen_mask]
        gs._scaling.data[frozen_mask] = orig_sc[frozen_mask]
        gs._rotation.data[frozen_mask] = orig_rot[frozen_mask]
        gs._opacity.data[frozen_mask] = orig_opac[frozen_mask]

    out_model = root / "refined_model"
    ply_out = out_model / "point_cloud/iteration_1/point_cloud.ply"
    ply_out.parent.mkdir(parents=True, exist_ok=True)
    gs.save_ply(str(ply_out))
    shutil.copy2(cfg["cameras"], out_model / "cameras.json")

    # Render 4 preview images (reference_view + 3 spread views)
    prev_dir = root / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    pick_idxs = sorted({0, n_views // 3, (2 * n_views) // 3, n_views - 1})
    previews = []
    with torch.no_grad():
        for pi in pick_idxs:
            stem, cam, _, _, _, _, _ = views_data[pi]
            im = (render(cam, gs, pipe, bg)["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pp = prev_dir / f"{stem}_refined.png"
            Image.fromarray(im).save(pp)
            previews.append(str(pp))

    summary = {
        "model": str(out_model),
        "point_cloud": str(ply_out),
        "cameras": str(out_model / "cameras.json"),
        "active_gaussians": int(active.sum().item()),
        "frozen_gaussians": int(frozen_mask.sum().item()),
        "iterations": iters,
        "views_used": len(views_data),
        "images": previews,
    }
    (root / "finetune_result.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
"""


def _project_bounds_indicator(entry, bounds, W, H, out_path: Path, depth_path=None):
    """Build a tight per-view repair mask (Black=0 repair, White=255 trust).

    When a rendered depth map is available, unprojects pixels back to 3D world space and
    marks ONLY pixels whose rendered surface actually falls inside `repair_bounds` (plus
    missing/zero-depth hole pixels whose camera ray intersects `repair_bounds`), then
    applies a gentle dilation. This avoids masking intact foreground/background pixels
    that merely fall behind empty upper air of a tall 3D AABB.
    """
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    R_c2w = np.asarray(entry["rotation"], dtype=np.float64)
    pos = np.asarray(entry["position"], dtype=np.float64)
    fx = float(entry["fx"]) * (W / float(entry["width"]))
    fy = float(entry["fy"]) * (H / float(entry["height"]))

    if depth_path and Path(depth_path).exists():
        depth = np.load(str(depth_path)).astype(np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.shape != (H, W):
            depth = np.asarray(
                Image.fromarray(depth.astype(np.float32)).resize((W, H), Image.Resampling.NEAREST),
                dtype=np.float64,
            )
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
        dx = (uu - W * 0.5) / fx
        dy = (vv - H * 0.5) / fy
        # World ray directions: d_world = d_cam @ R_c2w.T
        dirs = np.stack([dx, dy, np.ones_like(dx)], axis=-1) @ R_c2w.T

        # 1) Rendered surface point inside repair_bounds
        valid_d = np.isfinite(depth) & (depth > 0.05) & (depth < 50.0)
        pts_w = pos[None, None, :] + dirs * np.where(valid_d, depth, 0.0)[..., None]
        in_box = valid_d & ((pts_w >= lo[None, None, :]) & (pts_w <= hi[None, None, :])).all(axis=-1)

        # 2) Empty/unreconstructed hole pixels (invalid depth) whose camera ray intersects repair_bounds
        inv_d = np.where(np.abs(dirs) > 1e-8, 1.0 / np.where(np.abs(dirs) > 1e-8, dirs, 1.0), 1e12)
        t0 = (lo[None, None, :] - pos[None, None, :]) * inv_d
        t1 = (hi[None, None, :] - pos[None, None, :]) * inv_d
        tmin = np.maximum(np.minimum(t0, t1).max(axis=-1), 0.05)
        tmax = np.minimum(np.maximum(t0, t1).min(axis=-1), 50.0)
        ray_hits_box = tmax >= tmin
        hole_px = (~valid_d) & ray_hits_box

        repair_mask = in_box | hole_px
        if repair_mask.sum() >= 25:
            # Take the tight 2D convex hull of the depth-filtered pixels so any hollow interior
            # (where a carved hole looks through to a farther surface) or rim gap is sealed
            # cleanly without expanding into intact background above/around the repair region.
            # Native OPSD then handles the exact 20px boundary dilation.
            ys, xs = np.nonzero(repair_mask)
            # Subsample boundary pixels if dense for instant Graham scan
            stride = max(1, len(xs) // 4000)
            pts2 = sorted(set((int(x), int(y)) for x, y in zip(xs[::stride], ys[::stride])))
            def _cross(o, a, b):
                return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
            lower, upper = [], []
            for p in pts2:
                while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
                    lower.pop()
                lower.append(p)
            for p in reversed(pts2):
                while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
                    upper.pop()
                upper.append(p)
            hull = lower[:-1] + upper[:-1]
            img = Image.new("L", (W, H), 255)
            if len(hull) >= 3:
                ImageDraw.Draw(img).polygon(hull, fill=0)
            img.save(out_path)
            return str(out_path)

    # Fallback when no depth map is available: project 3x3x3 AABB corners
    xs = np.linspace(lo[0], hi[0], 3)
    ys = np.linspace(lo[1], hi[1], 3)
    zs = np.linspace(lo[2], hi[2], 3)
    pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    pc = (pts - pos) @ R_c2w
    valid = pc[:, 2] > 0.05
    img = Image.new("L", (W, H), 255)
    if valid.sum() >= 3:
        uv = np.stack([
            (pc[valid, 0] / pc[valid, 2]) * fx + W * 0.5,
            (pc[valid, 1] / pc[valid, 2]) * fy + H * 0.5,
        ], axis=1)
        pts2 = sorted(set((float(x), float(y)) for x, y in uv))
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lower = []
        for p in pts2:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts2):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        hull = lower[:-1] + upper[:-1]
        if len(hull) >= 3:
            ImageDraw.Draw(img).polygon(hull, fill=0)
    img.save(out_path)
    return str(out_path)


def _auto_diff_reproject_indicators(
    ref_view_name: str,
    ref_render_path: str,
    ref_depth_path: str,
    reference_path: str,
    view_names: list[str],
    rendered_images: list[str],
    by_name: dict,
    ind_dir: Path,
    repair_bounds=None,
):
    """Automatically build tight, 3D-consistent per-view masks from |render(ref) - reference|.

    1) Detects the exact damaged/shadow/hole/floater pixels on `ref_view_name` by comparing
       the current 3DGS render against the clean edited `reference` image.
    2) Unprojects ONLY those exact changed pixels to 3D using `ref_depth` (fitting a rim plane
       for any carved-through hole pixels that see farther background).
    3) Reprojects that 3D artifact point cloud into every other view to produce solid, smooth,
       360-degree-consistent masks that never touch intact background/furniture.
    Returns `(indicator_paths, seed_points_npy)` or `(None, None)` if diff is too small.
    """
    if not (ref_depth_path and Path(ref_depth_path).exists() and Path(reference_path).exists()):
        return None, None

    im_rend = Image.open(ref_render_path).convert("RGB")
    W, H = im_rend.size
    im_ref = Image.open(reference_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    # Smooth both slightly to ignore sub-pixel resampling jitter
    r1 = np.asarray(im_rend.filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32) / 255.0
    r2 = np.asarray(im_ref.filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32) / 255.0
    diff = np.abs(r1 - r2).mean(axis=-1)

    bg_noise = float(np.percentile(diff, 60))
    thr = max(0.075, bg_noise * 2.8 + 0.035)
    changed = diff > thr

    ref_entry = by_name[ref_view_name]
    R_c2w = np.asarray(ref_entry["rotation"], dtype=np.float64)
    pos = np.asarray(ref_entry["position"], dtype=np.float64)
    fx = float(ref_entry["fx"]) * (W / float(ref_entry["width"]))
    fy = float(ref_entry["fy"]) * (H / float(ref_entry["height"]))

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
    dx = (uu - W * 0.5) / fx
    dy = (vv - H * 0.5) / fy
    dirs = np.stack([dx, dy, np.ones_like(dx)], axis=-1) @ R_c2w.T

    # If repair_bounds is provided, restrict changed pixels to rays passing through repair_bounds
    if repair_bounds is not None:
        lo = np.asarray(repair_bounds[0], dtype=np.float64)
        hi = np.asarray(repair_bounds[1], dtype=np.float64)
        inv_d = np.where(np.abs(dirs) > 1e-8, 1.0 / np.where(np.abs(dirs) > 1e-8, dirs, 1.0), 1e12)
        t0 = (lo[None, None, :] - pos[None, None, :]) * inv_d
        t1 = (hi[None, None, :] - pos[None, None, :]) * inv_d
        tmin = np.maximum(np.minimum(t0, t1).max(axis=-1), 0.05)
        tmax = np.minimum(np.maximum(t0, t1).min(axis=-1), 50.0)
        changed = changed & (tmax >= tmin)

    # Morphological open (remove tiny specks) then close (fill small interior gaps)
    # In PIL L mode: 0 = changed (black), 255 = unchanged (white)
    m_img = Image.fromarray(np.where(changed, 0, 255).astype(np.uint8), mode="L")
    m_img = m_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    m_img = m_img.filter(ImageFilter.MinFilter(13)).filter(ImageFilter.MaxFilter(13))
    changed_clean = np.asarray(m_img) < 128

    if changed_clean.sum() < 120:
        return None, None

    # Unproject changed pixels to 3D using ref_depth (with rim-plane fallback for carved-through holes)
    depth = np.load(str(ref_depth_path)).astype(np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.shape != (H, W):
        depth = np.asarray(
            Image.fromarray(depth.astype(np.float32)).resize((W, H), Image.Resampling.NEAREST),
            dtype=np.float64,
        )
    valid_d = np.isfinite(depth) & (depth > 0.05) & (depth < 50.0)

    # Outer rim around changed_clean
    dilated = np.asarray(m_img.filter(ImageFilter.MinFilter(15))) < 128
    rim = dilated & (~changed_clean) & valid_d
    if rim.sum() >= 20:
        rim_d = depth[rim]
        d_med = float(np.median(rim_d))
        d_mad = float(np.median(np.abs(rim_d - d_med)))
        rim_pts = pos[None, :] + dirs[rim] * rim_d[:, None]
        rim_center = rim_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(rim_pts - rim_center, full_matrices=False)
        plane_n = vt[-1]
        plane_off = float(plane_n @ rim_center)
    else:
        valid_in = changed_clean & valid_d
        if valid_in.sum() < 20:
            return None, None
        d_med = float(np.median(depth[valid_in]))
        d_mad = float(np.median(np.abs(depth[valid_in] - d_med)))
        plane_n, plane_off = None, 0.0

    # Build 3D points for changed_clean pixels
    d_tol = max(0.35, 3.5 * d_mad)
    use_raw = changed_clean & valid_d & (np.abs(depth - d_med) <= d_tol)
    use_plane = changed_clean & (~use_raw)

    pts_list = []
    if use_raw.sum() > 0:
        pts_list.append(pos[None, :] + dirs[use_raw] * depth[use_raw][:, None])
    if use_plane.sum() > 0:
        d_rays = dirs[use_plane]
        if plane_n is not None:
            denom = d_rays @ plane_n
            t_hit = np.where(np.abs(denom) > 1e-4, (plane_off - float(plane_n @ pos)) / np.where(np.abs(denom) > 1e-4, denom, 1.0), d_med)
            t_hit = np.clip(t_hit, max(0.1, d_med - d_tol), d_med + d_tol)
        else:
            t_hit = np.full(len(d_rays), d_med, dtype=np.float64)
        pts_list.append(pos[None, :] + d_rays * t_hit[:, None])

    pts_3d = np.concatenate(pts_list, axis=0)
    if len(pts_3d) > 16000:
        stride = max(1, len(pts_3d) // 16000)
        pts_3d = pts_3d[::stride]

    seed_npy = ind_dir / "artifact_surface_3d.npy"
    np.save(str(seed_npy), pts_3d.astype(np.float32))

    # Reproject pts_3d into every target view
    indicator_paths = []
    for vn, img_p in zip(view_names, rendered_images):
        ip = ind_dir / f"{Path(vn).stem}_ind.png"
        if vn == ref_view_name:
            m_img.save(ip)
            indicator_paths.append(str(ip))
            continue
        with Image.open(img_p) as im_v:
            Wv, Hv = im_v.size
        ev = by_name[vn]
        Rv = np.asarray(ev["rotation"], dtype=np.float64)
        pv = np.asarray(ev["position"], dtype=np.float64)
        fxv = float(ev["fx"]) * (Wv / float(ev["width"]))
        fyv = float(ev["fy"]) * (Hv / float(ev["height"]))
        pc = (pts_3d - pv[None, :]) @ Rv
        z = pc[:, 2]
        valid_p = z > 0.05
        arr_v = np.full((Hv, Wv), 255, dtype=np.uint8)
        if valid_p.sum() >= 10:
            u = np.round((pc[valid_p, 0] / z[valid_p]) * fxv + Wv * 0.5).astype(np.int32)
            v = np.round((pc[valid_p, 1] / z[valid_p]) * fyv + Hv * 0.5).astype(np.int32)
            ok = (u >= 0) & (u < Wv) & (v >= 0) & (v < Hv)
            arr_v[v[ok], u[ok]] = 0
        im_mask = Image.fromarray(arr_v, mode="L")
        # Connect projected point samples into a smooth solid silhouette without over-expanding
        im_mask = im_mask.filter(ImageFilter.MinFilter(15)).filter(ImageFilter.MaxFilter(7))
        im_mask.save(ip)
        indicator_paths.append(str(ip))

    return indicator_paths, str(seed_npy)


def run(arguments, ctx):
    # Legacy 2D mode: direct call to native OPSD Refiner when no `model` is passed
    if not arguments.get("model"):
        return ctx.native("repair_views", arguments)

    model = str(arguments["model"])
    cameras = str(arguments.get("cameras") or (Path(model) / "cameras.json"))
    reference = str(arguments["reference"])
    cams_list = json.loads(Path(cameras).read_text())
    cams_sorted = sorted(cams_list, key=lambda c: c["img_name"])
    by_name = {c["img_name"]: c for c in cams_sorted}
    by_stem = {Path(c["img_name"]).stem: c for c in cams_sorted}

    ref_view_arg = arguments.get("reference_view")
    if ref_view_arg:
        ref_entry = by_name.get(ref_view_arg) or by_stem.get(Path(ref_view_arg).stem)
        if not ref_entry:
            raise ValueError(f"reference_view not found in cameras.json: {ref_view_arg}")
        ref_view_name = ref_entry["img_name"]
    else:
        ref_view_name = cams_sorted[0]["img_name"]

    # Choose views to render & refine (default 16 uniformly spread views including reference_view)
    if arguments.get("views"):
        view_names = list(arguments["views"])
        if ref_view_name not in view_names:
            view_names.insert(0, ref_view_name)
    else:
        k = int(arguments.get("num_views", 16))
        if len(cams_sorted) <= k:
            view_names = [c["img_name"] for c in cams_sorted]
        else:
            idxs = sorted({int(round(i * (len(cams_sorted) - 1) / max(1, k - 1))) for i in range(k)})
            view_names = [cams_sorted[i]["img_name"] for i in idxs]
            if ref_view_name not in view_names:
                view_names[0] = ref_view_name

    # Step 1: Render registered views from current 3DGS model
    render_res = int(arguments.get("resolution", 768))
    rend = ctx.call("render_gaussian", {
        "model": model,
        "cameras": cameras,
        "views": view_names,
        "resolution": render_res,
    })
    rendered_images = [rend["views"][vn]["image"] for vn in view_names]

    # Step 2: Prepare per-view repair indicators (black=repair, white=trust)
    ind_dir = Path(ctx.path("refiner_indicators"))
    ind_dir.mkdir(parents=True, exist_ok=True)
    seed_points_npy = None
    if arguments.get("indicators"):
        indicator_paths = list(arguments["indicators"])
        if len(indicator_paths) != len(rendered_images):
            raise ValueError("indicators length must match rendered views length")
    else:
        # Prefer 3D diff-reprojection from |render(reference_view) - reference|:
        # masks ONLY the actual damaged shadow/hole/floater pixels across all 360 views.
        indicator_paths, seed_points_npy = _auto_diff_reproject_indicators(
            ref_view_name=ref_view_name,
            ref_render_path=rend["views"][ref_view_name]["image"],
            ref_depth_path=rend["views"][ref_view_name].get("depth"),
            reference_path=reference,
            view_names=view_names,
            rendered_images=rendered_images,
            by_name=by_name,
            ind_dir=ind_dir,
            repair_bounds=arguments.get("repair_bounds"),
        )
        if not indicator_paths:
            if arguments.get("repair_bounds"):
                bounds = arguments["repair_bounds"]
                indicator_paths = []
                for vn, img_p in zip(view_names, rendered_images):
                    with Image.open(img_p) as im:
                        W, H = im.size
                    ip = ind_dir / f"{Path(vn).stem}_ind.png"
                    depth_p = rend["views"][vn].get("depth")
                    indicator_paths.append(_project_bounds_indicator(by_name[vn], bounds, W, H, ip, depth_path=depth_p))
            else:
                raise ValueError("End-to-end 3DGS mode could not auto-detect diff mask; provide `indicators` or `repair_bounds`")

    # Step 3: Run Multi-View Diffusion Refiner (OPSD)
    native_args = {
        "images": rendered_images,
        "indicators": indicator_paths,
        "reference": reference,
        "reference_view": ref_view_name,
        "cameras": cameras,
    }
    if arguments.get("steps") is not None:
        native_args["steps"] = int(arguments["steps"])
    if arguments.get("seed") is not None:
        native_args["seed"] = int(arguments["seed"])
    ref_out = ctx.native("repair_views", native_args)

    # Step 4: Warm-start local 3DGS finetuning on refined views (freezing untouched Gaussians!)
    ft_root = Path(ctx.path("local_3dgs_finetune"))
    ft_root.mkdir(parents=True, exist_ok=True)
    worker_cfg = {
        "_root": str(ft_root),
        "gaussian_repo": ctx.resources["gaussian_repo"],
        "model": model,
        "cameras": cameras,
        "refined_images": ref_out["images"],
        "indicators": indicator_paths,
        "repair_bounds": arguments.get("repair_bounds"),
        "seed_points_npy": seed_points_npy,
        "iterations": int(arguments.get("iterations", 1200)),
        "seed_gaussians": int(arguments.get("seed_gaussians", 4500)),
        "seed": int(arguments.get("seed", 0)),
    }
    cfg_path = ft_root / "config.json"
    cfg_path.write_text(json.dumps(worker_cfg, indent=2))
    worker_path = ft_root / "worker.py"
    worker_path.write_text(LOCAL_FINETUNE_WORKER)
    log_path = ft_root / "finetune.log"
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
    with log_path.open("w") as lf:
        p = subprocess.run(
            [ctx.resources["gaussian_python"], str(worker_path), str(cfg_path)],
            stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800,
        )
    if p.returncode != 0:
        raise RuntimeError(f"Local 3DGS Refiner finetune failed ({log_path}):\n" + log_path.read_text(errors="replace")[-4000:])

    ft_res = json.loads((ft_root / "finetune_result.json").read_text())
    return {
        "model": ft_res["model"],
        "point_cloud": ft_res["point_cloud"],
        "cameras": ft_res["cameras"],
        "refined_views": ref_out["images"],
        "refined_image_dir": ref_out["image_dir"],
        "reference_view": ref_out["reference_view"],
        "active_gaussians": ft_res["active_gaussians"],
        "frozen_gaussians": ft_res["frozen_gaussians"],
        "iterations": ft_res["iterations"],
        "images": ft_res["images"],
    }
