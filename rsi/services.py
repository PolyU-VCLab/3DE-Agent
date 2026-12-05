"""Fixed, metered native services used by evolving tools through local RPC."""
from __future__ import annotations

import base64
from io import BytesIO
import json
import os
import errno
import fcntl
from contextlib import contextmanager
from copy import copy
from pathlib import Path
import shutil
import stat
import time

import requests
from PIL import Image

from .api5 import Api5Client
from .common import ROOT, read, write, event, ident, confined
from .sandbox import run
from .errors import RuntimeInfrastructureError


def stage_colmap(scene, train, images):
    """Calibration is input data, but GraphDECO also writes points3D.ply here."""
    train = Path(train)
    train.mkdir()
    (train/'images').symlink_to(images, target_is_directory=True)
    shutil.copytree(Path(scene)/'sparse', train/'sparse', copy_function=shutil.copyfile)
    for path in [train/'sparse', *(p for p in (train/'sparse').rglob('*') if p.is_dir())]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    return train


def image_part(path, edge=896):
    with Image.open(path) as opened:
        image = opened.convert('RGB')
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=85)
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode(),
        'detail': 'high'}}


@contextmanager
def reserve_gpu(devices):
    """Reserve one configured GPU across concurrent local RSI processes."""
    devices = list(dict.fromkeys(str(device) for device in devices))
    if not devices or any(not device.isdecimal() for device in devices):
        raise ValueError('GPU devices must be a nonempty list of physical GPU indices')
    directory = ROOT / '.gpu_locks'
    directory.mkdir(exist_ok=True)
    while True:
        for device in devices:
            lock = (directory / (device + '.lock')).open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                yield device
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
            return
        time.sleep(.1)


class LoggedSession(requests.Session):
    def __init__(self, episode):
        super().__init__()
        self.episode = episode

    def request(self, method, url, **kwargs):
        event(self.episode, 'api_request', method=method, endpoint=url)
        return super().request(method, url, **kwargs)


class Services:
    def __init__(self, cfg, episode, task):
        self.cfg, self.episode, self.task = cfg, Path(episode), task
        api_key = os.environ.get('OPENAI_API_KEY') or (Path(cfg['api_key_file']).read_text().strip() if cfg.get('api_key_file') else '')
        base_url = os.environ.get('OPENAI_BASE_URL') or cfg['api_base_url']
        self.client = Api5Client(base_url, api_key, cfg['model'],
            model_cycle=cfg.get('model_cycle'),
            on_model_switch=lambda previous, current, reason: event(self.episode, 'decision_model_switched',
                previous=previous, current=current, reason=reason, visible_history_preserved=True))
        self.client.session = LoggedSession(episode)
        self.stop_error = None
        self.extra_inputs = []

    @property
    def inputs(self):
        return [s['root'] for s in self.task['scenes'].values()] + [
            str(Path(r['path']).parent) for r in self.task['references']] + self.extra_inputs

    def readable(self, path):
        path = Path(path).resolve()
        roots = [self.episode, *map(Path, self.inputs), *map(Path, (self.cfg.get('native_read_roots') or self.cfg.get('readonly_binds') or []))]
        if not any(path.is_relative_to(root.resolve()) for root in roots):
            raise ValueError('Input path is outside this task and native resources')
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def stage_files(self, files, destination):
        """Assemble existing artifacts under explicit filenames in this episode."""
        if not isinstance(files, dict) or not files:
            raise ValueError('Provide a nonempty filename-to-path mapping')
        sources = {}
        for name, path in files.items():
            if not name or name in {'.', '..'} or Path(name).name != name or '\\' in name:
                raise ValueError('Staged names must be plain filenames: ' + repr(name))
            source = self.readable(path)
            if not source.is_file():
                raise ValueError('Can only stage existing files: ' + str(source))
            sources[name] = source
        destination = confined(self.episode, destination)
        destination.mkdir(parents=True)
        for name, source in sources.items():
            shutil.copyfile(source, destination/name)
        return {'directory': str(destination), 'files': {name: str(destination/name) for name in sources}}

    def chat_messages(self, messages, tools=(), *, max_tokens=4096):
        return self.client.chat(messages, list(tools), max_tokens=max_tokens)

    def chat(self, prompt, images=(), *, edge=896):
        parts = [{'type': 'text', 'text': prompt}]
        parts += [image_part(self.readable(p), edge) for p in images]
        message = self.client.chat([{'role': 'user', 'content': parts}], [], max_tokens=4096)
        if message.get('tool_calls'):
            raise RuntimeError('A tool-free service response unexpectedly called tools')
        return message.get('content', '')

    def native(self, name, a, output):
        out = confined(self.episode, output) / ident('native')
        out.mkdir(parents=True)
        started = __import__('time').monotonic()
        event(self.episode, 'native_start', name=name, arguments=a, output=str(out))
        try:
            result = self._native(name, a, out)
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EROFS):
                exc = RuntimeInfrastructureError(str(exc), errno=exc.errno)
            if getattr(exc, 'data', {}).get('stop_run'):
                self.stop_error = exc
            event(self.episode, 'native_error', name=name, error=str(exc))
            raise exc
        event(self.episode, 'native_end', name=name, seconds=__import__('time').monotonic()-started,
              result=result)
        return result

    def _native(self, name, a, out):
        cfg = self.cfg
        if name == 'generate_image':
            path = self.client.generate_image(a['prompt'], out/'generated.png', model=cfg['image_model'])
            return {'image': str(path), 'images': [str(path)]}
        if name == 'edit_image':
            paths = [self.readable(p) for p in a['images']]
            edit_args = {'model': cfg['image_model'], 'target_index': a.get('target_index', 0)}
            if cfg.get('image_edit_workers', 1) > 1:
                with LoggedSession(self.episode) as session:
                    client = copy(self.client)
                    client.session = session
                    path = client.edit_images(paths, a['prompt'], out/'edited.png', **edit_args)
            else:
                path = self.client.edit_images(paths, a['prompt'], out/'edited.png', **edit_args)
            return {'image': str(path), 'images': [str(path)], 'api_audit': str(path.with_suffix('.api'))}
        if name == 'depth_warping':
            from .depth_warping import warp
            for key in ('image', 'depth', 'cameras', 'mask', 'target_depth'):
                if key in a:
                    self.readable(a[key])
            return warp(a, out)
        if name == 'render_gaussian':
            self.readable(a['model'])
            cameras = self.readable(a['cameras'])
            entries = read(cameras)
            by_stem = {Path(x['img_name']).stem: x for x in entries}
            selected = [by_stem[Path(v).stem] for v in a['views']]
            if not selected:
                raise ValueError('At least one camera is required')
            resolution = a.get('resolution', max(max(x['width'], x['height']) for x in selected))
            argv = [cfg['gaussian_python'], '-m', 'rsi.native_render',
                '--gaussian-model', a['model'], '--gaussian-repo', cfg['gaussian_repo'],
                '--camera-json', a['cameras'], '--output', out/'render', '--resolution', str(resolution)]
            for view in a['views']:
                argv += ['--view', view]
            with reserve_gpu([cfg['gpu']]):
                run(cfg, self.episode, argv, self.inputs, log=out/'process.log', native=True)
            rendered_views = {view: {'image': str(out/'render/rgb'/f'{Path(view).stem}.png'),
                                     'depth': str(out/'render/depth'/f'{Path(view).stem}.npy')}
                              for view in a['views']}
            return {'rgb': str(out/'render/rgb'), 'depth': str(out/'render/depth'),
                    'cameras': str(out/'render/all_cameras.json'),
                    'registered_cameras': str(cameras), 'views': rendered_views,
                    'images': [str(p) for p in sorted((out/'render/rgb').glob('*.png'))],
                    'rendered_model': a['model'],
                    'depth_convention': 'Opacity-normalized composited inverse camera-Z; a harmonic mean, not necessarily the nearest surface. Transparent, mixed-depth and occlusion-boundary pixels are uncertain.'}
        if name == 'reconstruct_gaussian':
            scene = self.readable(a['scene'])
            calibration = scene/'sparse/0'
            if not calibration.is_dir():
                raise FileNotFoundError(calibration)
            # Require the complete registered set. Never silently train a partial
            # edited scene or mix original target views into edited supervision.
            expected = {p.name: p for p in (scene/'images').iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')}
            mapped = isinstance(a['images'], dict)
            if mapped:
                supplied = a['images']
            else:
                images = self.readable(a['images'])
                supplied = {p.name: p for p in images.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')}
            if expected.keys() != supplied.keys():
                missing = sorted(expected.keys() - supplied.keys())
                extra = sorted(supplied.keys() - expected.keys())
                raise ValueError(f'Registered images mismatch: missing={len(missing)} {missing[:8]}, '
                                 f'extra={len(extra)} {extra[:8]}')
            actual = {key: self.readable(path) for key, path in supplied.items()} if mapped else supplied
            sizes = set()
            for key, path in actual.items():
                with Image.open(path) as edited, Image.open(expected[key]) as source:
                    if edited.size != source.size:
                        raise ValueError('Edited view dimensions differ from registered source: '+key)
                    sizes.add(edited.size)
            if len(sizes) != 1:
                raise ValueError('Mixed input dimensions are not supported')
            iterations = a.get('iterations', 7000)
            if not isinstance(iterations, int) or iterations <= 0:
                raise ValueError('iterations must be positive')
            if mapped:
                images = out/'registered_images'
                self.stage_files(actual, images)
            train = stage_colmap(scene, out/'input', images)
            argv = [cfg['gaussian_python'], cfg['gaussian_repo']+'/train.py',
                    '-s', train, '-m', out/'gaussian', '--iterations', str(iterations),
                    '--save_iterations', str(iterations), '--test_iterations', str(iterations),
                    '--disable_viewer', '-r', '1', '--data_device', 'cpu']
            with reserve_gpu([cfg['gpu']]):
                run(cfg, self.episode, argv, self.inputs, timeout=10800, log=out/'process.log', native=True)
            return {'model': str(out/'gaussian'), 'checkpoint': str(out/f'gaussian/point_cloud/iteration_{iterations}/point_cloud.ply')}
        envs = {'segment_image': 'sam_python', 'generate_object': 'trellis_python',
                'fast_reconstruction_camera_estimation': 'depth_python', 'repair_views': 'opsd_python'}
        if name not in envs:
            raise ValueError('Unknown native model: '+name)
        for key in ('image', 'mask', 'cameras', 'reference'):
            if key in a:
                self.readable(a[key])
        for key in ('images', 'indicators'):
            for path in a.get(key, []):
                self.readable(path)
        request = dict(name=name, arguments=a, resources=cfg['resources'],
                       output=str(out), result=str(out/'result.json'))
        write(out/'request.json', request)
        devices = cfg.get('sam_gpus', [cfg['gpu']]) if name == 'segment_image' else [cfg['gpu']]
        with reserve_gpu(devices) as device:
            native_cfg = {**cfg, 'gpu': device}
            event(self.episode, 'native_gpu', name=name, gpu=device, output=str(out))
            run(native_cfg, self.episode, [cfg[envs[name]], '-m', 'rsi.native_models', out/'request.json'],
                self.inputs, timeout=7200, log=out/'process.log', native=True)
        return read(out/'result.json')
