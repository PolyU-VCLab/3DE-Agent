from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ident(prefix):
    return prefix + '_' + uuid.uuid4().hex[:12]


def confined(root, path):
    root = Path(root).resolve()
    value = Path(path)
    value = (root / value).resolve() if not value.is_absolute() else value.resolve()
    if not value.is_relative_to(root):
        raise ValueError(f'Path must be within {root}')
    return value


def event(output_dir, kind, **data):
    item = dict(time=time.time(), kind=kind, **data)
    line = json.dumps(item, ensure_ascii=False, default=str)
    path = Path(output_dir) / 'events.jsonl'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (line + '\n').encode())
    finally:
        os.close(fd)
    print(line, flush=True)


def config(config_path=None):
    target = Path(config_path or os.environ.get('DE3_CONFIG') or (ROOT / 'config.local.json'))
    if not target.exists():
        raise FileNotFoundError(
            f'Config file not found: {target}. '
            f'Copy config.example.json to config.local.json and fill in your local paths and API settings.'
        )
    return read(target)
