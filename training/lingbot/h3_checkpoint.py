"""Process-local, streaming 55->85 adaptation for the pinned LingBot V2 base.
Never modifies the checkpoint. Use only for fresh H3 initialization, not resume.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import struct

PINNED_COMMIT = 'be969b8fd117fb70550c5d4bf4bc328211b5b1b6'
OLD_DIM, NEW_DIM, WIDTH = 55, 85, 768
SHAPES = {
    'model.state_proj.weight': (768, 55),
    'model.state_proj.bias': (768,),
    'model.action_in_proj.weight': (768, 55),
    'model.action_in_proj.bias': (768,),
    'model.action_out_proj.weight': (55, 768),
    'model.action_out_proj.bias': (55,),
}
AXES = {'model.state_proj.weight': 1, 'model.action_in_proj.weight': 1,
        'model.action_out_proj.weight': 0, 'model.action_out_proj.bias': 0}


def verify_headers(checkpoint):
    """Read bounded JSON headers only; reject duplicate/missing/changed projections."""
    found = {}
    for path in sorted(Path(checkpoint).glob('*.safetensors')):
        with path.open('rb') as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError(f'Truncated header: {path}')
            size, = struct.unpack('<Q', raw)
            if not 2 <= size <= 64 * 1024 * 1024:
                raise ValueError(f'Invalid header size: {path}')
            header = json.loads(f.read(size))
        for key in SHAPES:
            if key in header:
                if key in found:
                    raise ValueError(f'Duplicate {key}')
                entry = header[key]
                if tuple(entry['shape']) != SHAPES[key] or entry['dtype'] != 'F32':
                    raise ValueError(f'Unexpected base projection {key}: {entry}')
                found[key] = {'shape': entry['shape'], 'dtype': entry['dtype'], 'shard': path.name}
    if found.keys() != SHAPES.keys():
        raise ValueError(f'Missing projections: {SHAPES.keys() - found.keys()}')
    return found


def adapt_tensor(name, tensor):
    """Retain nonhand 0:39, move padding51:55 to81:85, zero hand39:81."""
    if name not in SHAPES:
        return tensor
    if tuple(tensor.shape) != SHAPES[name] or not tensor.is_floating_point():
        raise ValueError(f'Unexpected tensor {name}: {tuple(tensor.shape)} / {tensor.dtype}')
    if name not in AXES:
        return tensor
    axis = AXES[name]
    shape = list(tensor.shape)
    shape[axis] = NEW_DIM
    result = tensor.new_zeros(shape)
    result.narrow(axis, 0, 39).copy_(tensor.narrow(axis, 0, 39))
    result.narrow(axis, 81, 4).copy_(tensor.narrow(axis, 51, 4))
    return result


@contextmanager
def adapted_base_loader(checkpoint):
    """Install before runpy of official trainer; restore after it returns.

    Existing post_training missing/unexpected-key checks remain active. A shape
    guard prevents Tensor.copy_ broadcasting even for unrelated parameters.
    No full checkpoint allocation or disk write occurs.
    """
    verify_headers(checkpoint)
    from lingbotvla.models import module_utils as mu
    original_load, original_dispatch = mu._load_state_dict, mu._dispatch_parameter
    base = Path(checkpoint).resolve()

    class AdaptedIterator:
        def __init__(self, iterator):
            self.iterator = iterator
        def __iter__(self):
            for name, tensor in self.iterator:
                yield name, adapt_tensor(name, tensor)

    def load(path, **kwargs):
        if Path(path).resolve() != base:
            return original_load(path, **kwargs)  # Auxiliary model: never adapt.
        return [AdaptedIterator(it) for it in original_load(path, **kwargs)]

    def dispatch(model, name, tensor, dtensor_factory=None):
        module, leaf = mu._find_submodule(model, name)
        expected = tuple(module._parameters[leaf].shape)
        if tuple(tensor.shape) != expected:
            raise ValueError(f'Strict H3 shape mismatch {name}: {tuple(tensor.shape)} != {expected}')
        return original_dispatch(model, name, tensor, dtensor_factory)

    mu._load_state_dict, mu._dispatch_parameter = load, dispatch
    try:
        yield
    finally:
        mu._load_state_dict, mu._dispatch_parameter = original_load, original_dispatch
