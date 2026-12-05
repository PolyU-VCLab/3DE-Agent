#!/usr/bin/env python3
"""Visualize a 3DE-Agent inference run as a self-contained interactive HTML timeline.

Usage:
    python visualize_trace.py --run ./outputs/my_edit --out ./outputs/my_edit/trace.html
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path
from PIL import Image


def sanitize_text(text: str, run_dir: Path, scene_roots: list[str]) -> str:
    """Replace machine-specific absolute prefixes with portable placeholders."""
    out = str(text)
    out = out.replace(str(run_dir.resolve()), "<workspace>")
    for sr in sorted(scene_roots, key=len, reverse=True):
        if sr:
            out = out.replace(sr, "<scene>")
    # Strip any remaining /home/<user>/ or /data/<user>/ prefixes
    out = re.sub(r"/(?:home|data|Users)/[^/\s\"']+", "<root>", out)
    return out


def img_to_data_uri(img_path: Path, max_w: int = 440, quality: int = 82) -> str | None:
    if not img_path.is_file():
        return None
    try:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if im.width > max_w:
                h = max(1, int(round(im.height * max_w / im.width)))
                im = im.resize((max_w, h), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def parse_run(run_dir: Path):
    run_dir = run_dir.resolve()
    task = json.loads((run_dir / "task.json").read_text()) if (run_dir / "task.json").exists() else {}
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else {}

    scene_roots = []
    for sc in (task.get("scenes") or {}).values():
        for k in ("root", "gaussian", "colmap"):
            if sc.get(k):
                scene_roots.append(str(sc[k]))

    events = []
    ev_path = run_dir / "events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass

    # Group events by decision step
    steps = []
    cur = None
    action_by_id = {}
    t0 = events[0]["time"] if events else 0.0

    for ev in events:
        kind = ev.get("kind")
        if kind == "decision_start":
            cur = {
                "step": ev.get("step", len(steps)),
                "t_rel": ev.get("time", t0) - t0,
                "text": "",
                "actions": [],
                "images": [],
            }
            steps.append(cur)
        elif kind == "decision":
            if cur is None:
                cur = {"step": ev.get("step", len(steps)), "t_rel": ev.get("time", t0) - t0, "text": "", "actions": [], "images": []}
                steps.append(cur)
            cur["text"] = (ev.get("text") or "").strip()
        elif kind == "action_start":
            if cur is None:
                cur = {"step": 0, "t_rel": 0.0, "text": "", "actions": [], "images": []}
                steps.append(cur)
            act = {
                "id": ev.get("tool_call_id", ""),
                "name": ev.get("name", ""),
                "args": ev.get("arguments", {}),
                "t_start": ev.get("time", t0),
                "duration": None,
                "ok": None,
                "images": [],
            }
            cur["actions"].append(act)
            if act["id"]:
                action_by_id[act["id"]] = act
            # Capture viewed images directly from view_images args
            if act["name"] == "view_images" and isinstance(act["args"], dict):
                for p in act["args"].get("paths") or []:
                    act["images"].append(str(p))
        elif kind == "native_end":
            res = ev.get("result") or {}
            if cur and isinstance(res, dict) and res.get("images"):
                for p in res["images"][:6]:
                    if cur["actions"]:
                        cur["actions"][-1]["images"].append(str(p))
        elif kind == "action_end":
            act = action_by_id.get(ev.get("tool_call_id", ""))
            if act:
                act["ok"] = ev.get("ok")
                act["duration"] = max(0.0, ev.get("time", act["t_start"]) - act["t_start"])

    # Deduplicate images per action & keep only existing files
    for st in steps:
        for act in st["actions"]:
            seen = set()
            clean_imgs = []
            for p in act["images"]:
                if p not in seen and Path(p).is_file():
                    seen.add(p)
                    clean_imgs.append(p)
            act["images"] = clean_imgs[-8:]

    return {
        "run_dir": run_dir,
        "scene_roots": scene_roots,
        "task": task,
        "status": status,
        "result": result,
        "steps": steps,
    }


def render_html(parsed: dict, max_img_w: int = 440) -> str:
    run_dir = parsed["run_dir"]
    sroots = parsed["scene_roots"]
    task_info = parsed["task"].get("task") or {}
    instruction = task_info.get("instruction") or "(No instruction recorded)"
    scene = task_info.get("scene") or run_dir.name
    phase = parsed["result"].get("status") or parsed["status"].get("phase") or "unknown"
    summary = (parsed["result"].get("summary") or (parsed["status"].get("delivery") or {}).get("summary") or "").strip()
    total_steps = len(parsed["steps"])
    total_actions = sum(len(s["actions"]) for s in parsed["steps"])

    cards_html = []
    for st in parsed["steps"]:
        step_num = st["step"]
        t_rel = st["t_rel"]
        plan_txt = sanitize_text(st["text"], run_dir, sroots)
        plan_block = (
            f'<div class="plan"><span class="tag tag-plan">PLAN</span> {html.escape(plan_txt)}</div>'
            if plan_txt
            else ""
        )

        acts_html = []
        for act in st["actions"]:
            name = act["name"]
            ok = act["ok"]
            dur_s = f'{act["duration"]:.1f}s' if act["duration"] is not None else "—"
            badge_cls = "ok" if ok is True else ("err" if ok is False else "unk")
            badge_txt = "OK" if ok is True else ("ERR" if ok is False else "...")
            args_str = sanitize_text(json.dumps(act["args"], ensure_ascii=False, indent=2), run_dir, sroots)
            if len(args_str) > 1400:
                args_str = args_str[:1400] + "\n... (truncated)"

            imgs_html = ""
            if act["images"]:
                thumbs = []
                for p in act["images"]:
                    uri = img_to_data_uri(Path(p), max_w=max_img_w)
                    if uri:
                        lbl = html.escape(Path(p).name)
                        thumbs.append(
                            f'<figure class="thumb" onclick="openLightbox(this)">'
                            f'<img src="{uri}" alt="{lbl}" loading="lazy"/>'
                            f"<figcaption>{lbl}</figcaption></figure>"
                        )
                if thumbs:
                    imgs_html = f'<div class="gallery">{"".join(thumbs)}</div>'

            acts_html.append(
                f'<div class="action">'
                f'<div class="action-head">'
                f'<span class="tag tag-exec">EXECUTE</span> '
                f'<code class="tool-name">{html.escape(name)}</code>'
                f'<span class="meta-right"><span class="dur">{dur_s}</span>'
                f'<span class="badge {badge_cls}">{badge_txt}</span></span>'
                f"</div>"
                f'<details class="args"><summary>Arguments</summary><pre>{html.escape(args_str)}</pre></details>'
                f"{imgs_html}"
                f"</div>"
            )

        cards_html.append(
            f'<section class="step-card">'
            f'<div class="step-head"><span>Step {step_num}</span><span class="time">+{t_rel:.1f}s</span></div>'
            f"{plan_block}"
            f'{"".join(acts_html)}'
            f"</section>"
        )

    summary_block = (
        f'<div class="summary-box"><strong>Delivery Summary:</strong> {html.escape(sanitize_text(summary, run_dir, sroots))}</div>'
        if summary
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>3DE-Agent Trace — {html.escape(scene)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#263040; --text:#e6edf3; --muted:#8b949e; --teal:#14b8a6; --blue:#38bdf8; --ok:#22c55e; --err:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px 20px 64px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; line-height:1.5; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  header {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:22px 26px; margin-bottom:22px; }}
  h1 {{ margin:0 0 8px; font-size:24px; color:#fff; }}
  .inst {{ font-size:15.5px; color:#cbd5e1; margin:8px 0 12px; padding:10px 14px; background:#0f1620; border-left:3px solid var(--teal); border-radius:6px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:12px; font-size:13px; color:var(--muted); }}
  .stats span {{ background:#0f1620; padding:4px 10px; border-radius:999px; border:1px solid var(--border); }}
  .summary-box {{ margin-top:14px; padding:12px 14px; background:#0f2020; border:1px solid #155e59; border-radius:8px; font-size:14px; color:#d1fae5; }}
  .step-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 20px; margin-bottom:14px; }}
  .step-head {{ display:flex; justify-content:space-between; font-weight:700; font-size:15px; color:var(--blue); border-bottom:1px solid var(--border); padding-bottom:8px; margin-bottom:10px; }}
  .time {{ color:var(--muted); font-weight:500; font-size:13px; }}
  .plan {{ margin-bottom:10px; font-size:14.5px; color:#e2e8f0; }}
  .tag {{ display:inline-block; font-size:11px; font-weight:700; padding:2px 7px; border-radius:4px; margin-right:6px; letter-spacing:.4px; }}
  .tag-plan {{ background:#1e3a5f; color:#7dd3fc; }}
  .tag-exec {{ background:#113836; color:#5eead4; }}
  .action {{ background:#0f1620; border:1px solid #1f2a38; border-radius:8px; padding:10px 14px; margin-top:8px; }}
  .action-head {{ display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }}
  .tool-name {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:13.5px; color:#f8fafc; }}
  .meta-right {{ display:flex; align-items:center; gap:8px; }}
  .dur {{ font-size:12px; color:var(--muted); }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 7px; border-radius:999px; }}
  .badge.ok {{ background:#14532d; color:#86efac; }}
  .badge.err {{ background:#7f1d1d; color:#fca5a5; }}
  .badge.unk {{ background:#334155; color:#cbd5e1; }}
  details.args {{ margin-top:6px; font-size:12.5px; color:var(--muted); }}
  details.args summary {{ cursor:pointer; user-select:none; }}
  details.args pre {{ margin:6px 0 0; padding:10px; background:#090d12; border:1px solid #1e293b; border-radius:6px; overflow-x:auto; color:#cbd5e1; font-size:12px; }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(180px, 1fr)); gap:10px; margin-top:10px; }}
  .thumb {{ margin:0; background:#090d12; border:1px solid #243040; border-radius:6px; overflow:hidden; cursor:zoom-in; }}
  .thumb img {{ display:block; width:100%; height:auto; }}
  .thumb figcaption {{ font-size:11px; color:var(--muted); padding:4px 6px; text-align:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  #lb {{ position:fixed; inset:0; background:rgba(0,0,0,.88); display:none; align-items:center; justify-content:center; z-index:999; cursor:zoom-out; }}
  #lb img {{ max-width:92vw; max-height:92vh; border-radius:8px; box-shadow:0 12px 48px rgba(0,0,0,.6); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>3DE-Agent Execution Trace &middot; {html.escape(scene)}</h1>
    <div class="inst">&ldquo;{html.escape(instruction)}&rdquo;</div>
    <div class="stats">
      <span>Status: <strong>{html.escape(str(phase))}</strong></span>
      <span>Decision Steps: <strong>{total_steps}</strong></span>
      <span>Tool Actions: <strong>{total_actions}</strong></span>
    </div>
    {summary_block}
  </header>
  {"".join(cards_html)}
</div>
<div id="lb" onclick="this.style.display='none'"><img id="lb-img" src="" alt=""/></div>
<script>
function openLightbox(el){{ document.getElementById('lb-img').src = el.querySelector('img').src; document.getElementById('lb').style.display='flex'; }}
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Export a 3DE-Agent run trace to a self-contained HTML viewer.")
    ap.add_argument("--run", required=True, type=Path, help="Path to an edit.py output directory.")
    ap.add_argument("--out", default=None, type=Path, help="Output HTML path (default: <run>/trace.html).")
    ap.add_argument("--max-img-width", default=440, type=int, help="Max thumbnail width in pixels (default: 440).")
    args = ap.parse_args()

    parsed = parse_run(args.run)
    out_path = args.out or (args.run / "trace.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html(parsed, max_img_w=args.max_img_width), encoding="utf-8")
    print(f"Saved trace viewer ({len(parsed['steps'])} steps) -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
