"""3DE-Agent Inference Controller: 1:1 aligned editing-only Plan-Execute-Verify loop."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import time

from .common import read, write, event, ident
from .errors import ToolFailure
from .inspect_3d import inspect_gaussian, uniform_indices, visualize_prediction
from .sandbox import run
from .services import image_part
from .timing import summarize_edit_timing

S = {'type': 'string'}
STRINGS = {'type': 'array', 'items': S}


def schema(props, req):
    return {'type': 'object', 'properties': props, 'required': req, 'additionalProperties': False}


EDITING_SYSTEM = (
    "You are a 3D editing agent. Complete the supplied instruction using the available tools. "
    "Inspect outputs and deliver a 3D Gaussian in the target COLMAP frame. "
    "Preserve registered cameras and aspect ratios. Report failure honestly. "
    "Before calling finalize_gaussian, inspect the final model across diverse registered viewpoints "
    "(including front, side, rear, and held-out views not used for editing). "
    "Do not deliver while obvious fixable visual artifacts remain (such as seams, residual geometry, "
    "floating splats, or view-inconsistent appearance) merely by noting them as limitations; if your "
    "current approach leaves visible defects and budget remains, diagnose the root cause and switch "
    "to a stronger multi-view refinement or editing strategy. "
    "This is an editing-only run; do not improve tools."
)


def editing_schemas():
    items = [
        ('run_command', 'Run a local shell command inside the episode-only writable sandbox. Native model repositories are readonly; no previous edit workflows are available.',
         schema({'command': S, 'timeout_seconds': {'type': 'integer'}}, ['command'])),
        ('view_images', 'Inspect actual images at supplied paths; preserves aspect ratio and labels each image. Use to inspect outputs, not just path metadata.',
         schema({'paths': STRINGS}, ['paths'])),
        ('stage_files', 'Stage existing task artifacts under explicit filenames into one new directory, copying bytes unchanged. Use this for any tool that expects its inputs together in a directory.',
         schema({'files': {'type': 'object', 'minProperties': 1, 'additionalProperties': S}}, ['files'])),
        ('view_prediction', 'Visualize a DA3 NPZ prediction as depth maps and camera centres for observation and diagnosis. Camera coordinates are not COLMAP-aligned.',
         schema({'prediction': S}, ['prediction'])),
        ('read_tool', 'Inspect current function goal, interface and implementation.',
         schema({'name': S, 'version': S}, ['name'])),
        ('finalize_gaussian', 'Deliver the final 3D Gaussian in the target COLMAP frame and finish editing.',
         schema({'model': S, 'summary': S}, ['model', 'summary'])),
        ('fail_editing', 'Report that the editing instruction could not be completed honestly.',
         schema({'reason': S}, ['reason'])),
    ]
    return [{'type': 'function', 'function': {'name': n, 'description': d, 'parameters': p}} for n, d, p in items]


def prune_old_images(messages, keep_last=4):
    # Only older image bytes are replaced with explicit markers. Images can be
    # reopened by path; the last four visual observations remain in context.
    visual = [m for m in messages if isinstance(m.get('content'), list)
              and any(p.get('type') == 'image_url' for p in m['content'])]
    for message in visual[:-keep_last]:
        message['content'] = [
            p if p.get('type') != 'image_url' else
            {'type': 'text', 'text': '[Older image bytes omitted; reopen by path if needed]'}
            for p in message['content']
        ]


class Agent:
    def __init__(self, cfg, engine):
        self.cfg, self.engine = cfg, engine
        self.services, self.library = engine.services, engine.library
        self.episode, self.task = engine.episode, engine.task
        self.phase = 'editing'
        self.delivery = None
        self.error = None
        self.finished = False
        self.started = time.time()
        self.next_step = 0

        public_task = dict(self.task, scenes={
            name: {
                **{k: v for k, v in scene.items() if k != 'views'},
                'view_count': len(scene.get('views', [])),
                'sample_view_names': [
                    scene['views'][i]['name']
                    for i in uniform_indices(len(scene.get('views', [])))
                ] if scene.get('views') else [],
            }
            for name, scene in self.task['scenes'].items()
        })
        self.messages = [
            {'role': 'system', 'content': EDITING_SYSTEM},
            {'role': 'user', 'content': json.dumps({
                'instruction': self.task['task']['instruction'],
                'inputs': public_task,
                'workspace': str(self.episode),
                'native_resources': cfg.get('resources', {}),
                'native_environments': {k: v for k, v in cfg.items() if k.endswith('_python')},
                'stable_tools': engine.selected,
                'sdk': 'run(arguments,ctx)->dict; ctx.native(name,args), ctx.call(name,args), ctx.chat(prompt,images), ctx.path(relative_name), ctx.output, ctx.resources',
            }, ensure_ascii=False)},
        ]

    def state(self, **extra):
        write(self.episode / 'status.json', dict(
            task=self.task['task']['task_id'],
            phase=self.phase,
            started=self.started,
            updated=time.time(),
            delivery=self.delivery,
            error=self.error,
            selected=self.engine.selected,
            next_step=self.next_step,
            **extra,
        ))

    def finish_edit(self, model=None, summary=None, error=None):
        elapsed = time.time() - self.started
        timing = summarize_edit_timing(self.episode / 'events.jsonl', elapsed)
        self.delivery = {'model': str(model), 'summary': summary} if model else None
        self.error = error
        self.finished = True
        self.phase = 'complete' if model else 'failed'
        result = {
            'status': 'delivered' if model else 'failed',
            'model': str(model) if model else None,
            'summary': summary,
            'error': error,
            'edit_elapsed_seconds': elapsed,
            'edit_timing': timing,
        }
        write(self.episode / 'result.json', result)
        self.state()
        return result

    def dispatch(self, name, a):
        if getattr(self.services, 'stop_error', None):
            raise self.services.stop_error
        if name in self.engine.selected:
            return self.engine.invoke(name, a)
        if name == 'run_command':
            (self.episode / 'experiments').mkdir(exist_ok=True)
            return run(self.cfg, self.episode, ['/bin/bash', '-c', a['command']],
                       self.services.inputs, timeout=a.get('timeout_seconds', 600))
        if name == 'view_images':
            if not a['paths'] or len(a['paths']) > 12:
                raise ValueError('Inspect 1-12 images per call')
            from PIL import Image
            paths = []
            for p in a['paths']:
                rp = self.services.readable(p)
                if rp.is_dir():
                    raise ValueError(f'Not an image file (is a directory): {rp}')
                with Image.open(rp) as im:
                    im.verify()
                paths.append(str(rp))
            return {'images': paths, 'viewed': paths}
        if name == 'stage_files':
            return self.services.stage_files(a['files'], self.episode / 'handoff' / ident('files'))
        if name == 'view_prediction':
            prediction = self.services.readable(a['prediction'])
            images = visualize_prediction(prediction, self.episode / 'previews' / ident('prediction'))
            return {'images': images, 'coordinate_frame': 'DA3 predicted; not COLMAP-aligned'}
        if name == 'read_tool':
            version = a.get('version') or self.engine.selected.get(a['name'])
            if not version:
                raise ValueError('Unknown function: ' + a['name'])
            directory, meta = self.library.version(version)
            if meta['name'] != a['name']:
                raise ValueError('Requested function and version mismatch')
            return {
                'contract': self.library.contract(a['name'], version),
                'manifest': meta,
                'source': (directory / 'implementation.py').read_text(),
            }
        if name == 'finalize_gaussian':
            model = self.services.readable(a['model'])
            info = inspect_gaussian(model)
            event(self.episode, 'editing_delivered', model=str(model), summary=a['summary'], info=info)
            return self.finish_edit(model=model, summary=a['summary'])
        if name == 'fail_editing':
            event(self.episode, 'editing_failed', reason=a['reason'])
            return self.finish_edit(error=a['reason'])
        raise ValueError('Unknown action: ' + name)

    def execute_call(self, call):
        fn = call['function']['name']
        raw_args = call['function'].get('arguments') or '{}'
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception as exc:
            return call, {'error': f'Invalid JSON arguments: {exc}'}
        event(self.episode, 'action_start', name=fn, tool_call_id=call['id'], arguments=args)
        try:
            result = self.dispatch(fn, args)
        except ToolFailure as exc:
            result = {'error': str(exc), 'details': exc.data}
        except Exception as exc:
            result = {'error': f'{type(exc).__name__}: {exc}'}
        ok = not (isinstance(result, dict) and result.get('error'))
        event(self.episode, 'action_end', name=fn, tool_call_id=call['id'], ok=ok)
        return call, result

    def execute_calls(self, calls):
        worker_limit = self.cfg.get('image_edit_workers', 1)
        for name, same_tool in groupby(calls, key=lambda call: call['function']['name']):
            batch = list(same_tool)
            if self.phase == 'editing' and name == 'edit_image' and min(worker_limit, len(batch)) > 1:
                workers = min(worker_limit, len(batch))
                event(self.episode, 'image_edits_parallel', calls=len(batch), workers=workers)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    yield from pool.map(self.execute_call, batch)
            else:
                yield from map(self.execute_call, batch)

    def tools(self):
        return self.library.schemas(self.engine.selected) + editing_schemas()

    def run(self):
        edit_steps = int(self.cfg.get('max_steps') or self.cfg.get('edit_steps') or 40)
        self.state()
        for step in range(self.next_step, edit_steps):
            if self.finished:
                break
            prune_old_images(self.messages)
            self.state(step=step, model_wait_started=time.time())
            event(self.episode, 'decision_start', step=step, phase=self.phase)
            message = self.services.client.chat(
                self.messages,
                self.tools(),
                max_tokens=16000,
                reasoning_effort='high',
                parallel_tool_calls=True,
            )
            self.messages.append(message)
            calls = message.get('tool_calls') or []
            event(self.episode, 'decision', step=step, phase=self.phase,
                  text=message.get('content'), calls=calls)
            if not calls:
                self.finish_edit(error='Agent ended without final Gaussian: ' + (message.get('content') or ''))
                write(self.episode / 'conversation.json', self.messages)
                self.state(step=step)
                return self.delivery

            images = []
            for call, result in self.execute_calls(calls):
                name = call['function']['name']
                self.messages.append({
                    'role': 'tool',
                    'tool_call_id': call['id'],
                    'content': json.dumps(result, ensure_ascii=False, default=str),
                })
                if name in ('view_images', 'view_prediction') and isinstance(result, dict) and 'images' in result:
                    images.extend(result['images'])
            if images:
                parts = []
                for path in images:
                    parts += [{'type': 'text', 'text': path}, image_part(path)]
                self.messages.append({'role': 'user', 'content': parts})

            self.next_step = step + 1
            write(self.episode / 'conversation.json', self.messages)
            self.state(step=step)
            if self.finished:
                return self.delivery

        if not self.finished:
            self.finish_edit(error='Editing decision budget exhausted; no Gaussian delivered')
        return self.delivery
