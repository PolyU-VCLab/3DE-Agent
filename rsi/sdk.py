"""Small fixed SDK available to tool implementations inside the readonly sandbox.

Candidate tools implement run(arguments: dict, ctx: Context) -> dict. Return JSON
values (string-keyed dicts, lists, strings, finite numbers, booleans and None).
Path values, including nested paths, are converted to strings at the tool boundary.
Write large arrays and other artifacts to files and return their paths.
They may compose native models, other functions and internal VLM calls. There is
no separately prompted tool-improving agent: the main editing agent authors code.
"""
import json
import os
from pathlib import Path
import requests


class Context:
    def __init__(self, endpoint, token, output, resources, stack=()):
        self.endpoint, self.token = endpoint, token
        self.output = Path(output)
        self.resources = resources
        self.stack = list(stack)

    def path(self, name):
        """Return a pathlib.Path inside the invocation's writable output directory."""
        value = (self.output / name).resolve()
        if not value.is_relative_to(self.output.resolve()):
            raise ValueError('Output escaped invocation directory')
        value.parent.mkdir(parents=True, exist_ok=True)
        return value

    def _rpc(self, method, data):
        session = requests.Session()
        session.trust_env = False
        response = session.post(self.endpoint, json={'method': method, 'data': data},
                                headers={'Authorization': 'Bearer ' + self.token}, timeout=10800)
        response.raise_for_status()
        value = response.json()
        if not value['ok']:
            raise RuntimeError(json.dumps(value))
        return value['result']

    def native(self, name, arguments):
        return self._rpc('native', {'name': name, 'arguments': arguments,
                                    'output': str(self.output)})

    def call(self, name, arguments):
        return self._rpc('tool', {'name': name, 'arguments': arguments, 'stack': self.stack})

    def chat(self, prompt, images=()):
        return self._rpc('chat', {'prompt': prompt, 'images': list(map(str, images))})
