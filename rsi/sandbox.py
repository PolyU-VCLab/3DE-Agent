"""Readonly native dependencies; writable current episode only. No old solutions."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from .common import ROOT
from .errors import RuntimeInfrastructureError


def cache_environment(work):
    """Route dependency writes, including import-time locks, into the episode.

    HOME is unchanged. Model snapshots stay in the readonly HF_HUB_CACHE; mutable
    kernels/modules/assets have explicit separate locations. Apply this at the
    actual subprocess boundary, not only in a candidate's wrapper process.
    """
    cache = Path(work).resolve()/'.cache'
    directories = {
        'XDG_CACHE_HOME': cache, 'XDG_CONFIG_HOME': cache/'config',
        'TORCH_HOME': cache/'torch', 'TORCH_EXTENSIONS_DIR': cache/'torch_extensions',
        'TRITON_CACHE_DIR': cache/'triton', 'CUDA_CACHE_PATH': cache/'cuda',
        'NUMBA_CACHE_DIR': cache/'numba', 'MPLCONFIGDIR': cache/'matplotlib',
        'HF_HOME': cache/'huggingface', 'HF_MODULES_CACHE': cache/'huggingface/modules',
        'HF_ASSETS_CACHE': cache/'huggingface/assets',
    }
    for path in [*directories.values(), cache/'flex_gemm']:
        path.mkdir(parents=True, exist_ok=True)
    flex_cache = cache/'flex_gemm/autotune_cache.json'
    existing = Path.home()/'.flex_gemm/autotune_cache.json'
    if not flex_cache.exists() and existing.is_file():
        shutil.copyfile(existing, flex_cache)
    return {**{key:str(path) for key,path in directories.items()},
            'FLEX_GEMM_AUTOTUNE_CACHE_PATH': str(flex_cache)}


def process_failure(returncode, output, *, native, log=None):
    if native and re.search(
        r'(?:PermissionError:|(?:OSError|IOError):\s*\[Errno (?:13|30)\]|'
        r'Read-only file system|Permission denied|ModuleNotFoundError:|'
        r'huggingface_hub\.errors\.LocalEntryNotFoundError:)', output, flags=re.IGNORECASE):
        raise RuntimeInfrastructureError(
            'Native process could not access a required runtime file or dependency.\n' + output[-7000:],
            returncode=returncode, log=str(log) if log else None)
    raise RuntimeError(f'Process exit {returncode}; log={log}\n{output[-7000:]}')


def command(cfg, work, argv, inputs=()):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    # Hide old policies/runs and all unbound benchmark scenes. Re-expose only
    # native model repositories, native weights, and the bound input scenes.
    hidden = [Path(x) for x in cfg['hidden_roots']]
    allowed = [Path(x) for x in cfg['native_read_roots']] + [Path(x) for x in inputs]
    args = ['/usr/bin/bwrap', '--die-with-parent', '--unshare-pid',
            '--ro-bind', '/', '/', '--proc', '/proc', '--dev-bind', '/dev', '/dev',
            '--tmpfs', '/tmp']
    for root in hidden:
        args += ['--tmpfs', str(root)]
    for path in (ROOT / 'library', ROOT / 'experience', ROOT / 'runs', ROOT / 'deliveries'):
        if path.exists():
            args += ['--tmpfs', str(path)]
    for path in sorted(set(p.resolve() for p in allowed), key=lambda p: len(str(p))):
        args += ['--ro-bind', str(path), str(path)]
    # Expose only this episode, not sibling runs/held-out evaluation outputs.
    args += ['--bind', str(work), str(work), '--chdir', str(work)]
    env = dict(os.environ)
    env.update(cache_environment(work))
    env.update(CUDA_VISIBLE_DEVICES=str(cfg['gpu']), OMP_NUM_THREADS='4',
               PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_CACHE=cfg['hf_cache'])
    return args + ['--'] + [str(x) for x in argv], env


def run(cfg, work, argv, inputs=(), timeout=1800, log=None, native=False):
    args, env = command(cfg, work, argv, inputs)
    if log:
        with Path(log).open('w') as output:
            result = subprocess.run(args, env=env, stdout=output, stderr=subprocess.STDOUT,
                                    timeout=timeout)
        if result.returncode:
            tail = Path(log).read_text(errors='replace')[-7000:]
            process_failure(result.returncode, tail, native=native, log=log)
        return {'log': str(log), 'returncode': 0}
    result = subprocess.run(args, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, text=True)
    if result.returncode:
        process_failure(result.returncode, result.stdout, native=native)
    return {'stdout': result.stdout[-16000:], 'returncode': 0}
