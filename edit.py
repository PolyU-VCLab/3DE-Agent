#!/usr/bin/env python3
"""3DE-Agent Inference CLI: edit any COLMAP-registered 3D Gaussian Splatting scene."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rsi.agent import Agent
from rsi.common import config, event, write
from rsi.engine import Engine
from rsi.library import Library
from rsi.services import Services


def build_task_payload(scene_dir: Path, instruction: str, scene_name: str, task_id: str, references: list[str]):
    scene_dir = scene_dir.resolve()
    cam_path = scene_dir / 'cameras.json'
    if not cam_path.exists():
        raise FileNotFoundError(f'cameras.json not found in {scene_dir}')
    plys = sorted(scene_dir.rglob('point_cloud.ply'))
    if not plys:
        raise FileNotFoundError(f'No point_cloud.ply found under {scene_dir}')
    cams = json.loads(cam_path.read_text())
    views = []
    for c in cams:
        R = c['rotation']  # c2w 3x3
        pos = c['position']
        # Build w2c 3x4
        Rt = [[R[j][i] for j in range(3)] for i in range(3)]
        t = [-(Rt[r][0]*pos[0] + Rt[r][1]*pos[1] + Rt[r][2]*pos[2]) for r in range(3)]
        w2c = [Rt[r] + [t[r]] for r in range(3)]
        w, h = int(c['width']), int(c['height'])
        fx, fy = float(c['fx']), float(c['fy'])
        cx, cy = float(c.get('cx', w / 2.0)), float(c.get('cy', h / 2.0))
        views.append({
            'name': c.get('img_name', f"view_{c.get('id', len(views)):04d}"),
            'width': w,
            'height': h,
            'intrinsics': [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            'w2c': w2c,
        })
    return {
        'task': {
            'task_id': task_id,
            'scene': scene_name,
            'instruction': instruction,
            'ordered_images': references,
        },
        'binding': {'scene_ids': [scene_name], 'target_scene': scene_name},
        'scenes': {
            scene_name: {
                'root': str(scene_dir.parent if (scene_dir.parent / 'images').is_dir() else scene_dir),
                'gaussian': str(scene_dir),
                'checkpoint': str(plys[-1]),
                'cameras': str(cam_path),
                'images': str(scene_dir.parent / 'images') if (scene_dir.parent / 'images').is_dir() else str(scene_dir),
                'colmap': str(scene_dir.parent) if (scene_dir.parent / 'sparse').is_dir() else str(scene_dir),
                'views': views,
            }
        },
        'references': [{'path': r} for r in references],
    }


def main():
    parser = argparse.ArgumentParser(description='Run 3DE-Agent inference with Multi-View Refiner.')
    parser.add_argument('--scene', required=True, type=Path, help='Path to COLMAP-registered 3DGS model directory (contains cameras.json & point_cloud/).')
    parser.add_argument('--instruction', required=True, type=str, help='Natural language 3D editing instruction.')
    parser.add_argument('--output', required=True, type=Path, help='Output workspace directory for this editing run.')
    parser.add_argument('--config', default=None, type=Path, help='Path to config.local.json (or set DE3_CONFIG).')
    parser.add_argument('--scene-name', default=None, type=str, help='Logical scene name (defaults to folder name).')
    parser.add_argument('--reference', action='append', default=[], help='Optional reference image path(s) for multimodal editing.')
    parser.add_argument('--gpu', default='0', type=str, help='GPU index to assign (default: 0).')
    parser.add_argument('--max-steps', default=None, type=int, help='Maximum agent reasoning steps.')
    args = parser.parse_args()

    cfg = config(args.config)
    cfg['gpu'] = str(args.gpu)
    cfg['sam_gpus'] = [str(args.gpu)]
    if args.max_steps is not None:
        cfg['max_steps'] = args.max_steps
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))

    episode = args.output.resolve()
    episode.mkdir(parents=True, exist_ok=True)
    scene_name = args.scene_name or args.scene.resolve().name
    task = build_task_payload(args.scene, args.instruction, scene_name, episode.name, [str(Path(r).resolve()) for r in args.reference])
    write(episode / 'task.json', task)

    lib = Library(ROOT / 'library')
    services = Services(cfg, episode, task)
    engine = Engine(cfg, episode, task, lib, services)
    event(episode, 'episode_start', task_id=episode.name, mode='inference')
    try:
        agent = Agent(cfg, engine)
        delivery = agent.run()
        print(json.dumps({'finished': agent.finished, 'phase': agent.phase, 'delivery': delivery, 'error': agent.error}, indent=2))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
