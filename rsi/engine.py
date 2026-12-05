"""Immutable tool snapshot execution and authenticated localhost model gateway."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import shutil
import threading
import time

from jsonschema import validate

from .common import read, write, event, ident
from .sandbox import run


class Engine:
    def __init__(self, cfg, episode, task, library, services):
        self.cfg, self.episode, self.task = cfg, Path(episode), task
        self.library, self.services = library, services
        self.selected = library.current()
        self.token = secrets.token_urlsafe(32)
        self.calls = {}
        self.active_calls = threading.local()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get('Authorization') != 'Bearer ' + engine.token:
                    self.send_error(403)
                    return
                try:
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    method, data = request['method'], request['data']
                    if engine.services.stop_error:
                        raise engine.services.stop_error
                    if method == 'native':
                        result = engine.services.native(data['name'], data['arguments'], data['output'])
                    elif method == 'tool':
                        result = engine.invoke(data['name'], data['arguments'], stack=data['stack'])
                    elif method == 'chat':
                        result = engine.services.chat(data['prompt'], data.get('images', []))
                    else:
                        raise ValueError('Unknown SDK method')
                    response = {'ok': True, 'result': result}
                except Exception as exc:
                    if getattr(exc, 'data', {}).get('stop_run'):
                        engine.services.stop_error = exc
                    response = {'ok': False, 'error': str(exc),
                                'stop_run': bool(engine.services.stop_error)}
                payload = json.dumps(response).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.endpoint = 'http://127.0.0.1:' + str(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def invoke(self, name, arguments, version=None, record=True, stack=()):
        version = version or self.selected[name]
        if version in stack:
            raise ValueError('Cyclic tool composition. Use ctx.native for a primitive call or a local loop for iterative refinement, not a call back to the same selected implementation.')
        directory, meta = self.library.version(version)
        if meta['name'] != name:
            raise ValueError('Function name and version disagree')
        validate(arguments, meta['schema'])
        call_id = ident('call')
        output = self.episode/'calls'/call_id
        output.mkdir(parents=True)
        snapshot = output/'implementation.py'
        shutil.copy2(directory/'implementation.py', snapshot)
        resources = dict(self.cfg['resources'])
        for resource_name in ('gaussian_python', 'trellis_python'):
            if self.cfg.get(resource_name):
                resources[resource_name] = self.cfg[resource_name]
        request = dict(source=str(snapshot), endpoint=self.endpoint, token=self.token, stack=[*stack,version],
                       output=str(output), resources=resources,
                       arguments=arguments, result=str(output/'result.json'))
        write(output/'request.json', request)
        start = time.monotonic()
        event(self.episode, 'tool_start', name=name, call_id=call_id, version=version, arguments=arguments)
        try:
            run(self.cfg, self.episode, [self.cfg['python'], '-m', 'rsi.worker', output/'request.json'],
                self.services.inputs, timeout=10800, log=output/'process.log')
            result = read(output/'result.json')
            if self.services.stop_error:
                raise self.services.stop_error
            status = 'success'
        except Exception as exc:
            if self.services.stop_error:
                raise self.services.stop_error
            result, status = {'error': str(exc)}, 'failed'
        seconds = time.monotonic() - start
        case = dict(call_id=call_id, name=name, version=version, arguments=arguments,
                    result=result, status=status, seconds=seconds,
                    scene_ids=list(self.task['scenes']),
                    task_id=self.task['task']['task_id'], episode=str(self.episode),
                    binding=self.task['binding'], inputs=self.services.inputs)
        self.calls[call_id] = case
        if record:
            self.library.record_case(case)
        event(self.episode, 'tool_end', **case)
        return {**result, 'call_id':call_id, 'status':status, 'version':version}
