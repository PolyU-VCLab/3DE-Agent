"""Load TRELLIS checkpoints without random initialization that is overwritten."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch


@contextmanager
def skip_random_initialization():
    import torch
    # Keep zeros/constants and deterministic buffers intact. Only skip random
    # nn.init operations while constructing a fully checkpoint-backed model.
    names = ('uniform_', 'normal_', 'trunc_normal_', 'xavier_uniform_',
             'xavier_normal_', 'kaiming_uniform_', 'kaiming_normal_',
             'orthogonal_', 'sparse_')
    with ExitStack() as stack:
        for name in names:
            stack.enter_context(patch.object(torch.nn.init, name,
                lambda tensor, *args, **kwargs: tensor))
        yield


def load_checkpoint_model(models, path, **kwargs):
    from safetensors.torch import load_file
    config_file, model_file = Path(f'{path}.json'), Path(f'{path}.safetensors')
    if not (config_file.is_file() and model_file.is_file()):
        from huggingface_hub import hf_hub_download
        parts = str(path).split('/')
        repo_id, name = '/'.join(parts[:2]), '/'.join(parts[2:])
        config_file = Path(hf_hub_download(repo_id, f'{name}.json'))
        model_file = Path(hf_hub_download(repo_id, f'{name}.safetensors'))
    config = json.loads(config_file.read_text())
    with skip_random_initialization():
        model = getattr(models, config['name'])(**config['args'], **kwargs)
    # Never return a partially loaded model: skipped parameters must ALL be
    # supplied by the checkpoint. A mismatch is an error, not a fallback.
    state = load_file(str(model_file))
    # Upstream SparseStructureFlowModel derives this buffer from an arange
    # coordinate grid; released checkpoints intentionally omit it. It is not
    # a learned weight and its deterministic constructor was NOT skipped.
    buffers = dict(model.named_buffers())
    if 'rope_phases' not in state and 'rope_phases' in buffers:
        state['rope_phases'] = buffers['rope_phases']
    model.load_state_dict(state, strict=True)
    return model


def load_pipeline(pipeline_type, model_id):
    from trellis2 import models
    with patch.object(models, 'from_pretrained',
                      lambda path, **kw: load_checkpoint_model(models, path, **kw)):
        return pipeline_type.from_pretrained(model_id)
