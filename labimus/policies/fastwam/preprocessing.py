"""FastWAM boundary: raw camera RGB to training channels, native joints unchanged."""
import numpy as np
from PIL import Image, ImageOps

H3 = {'109', '106a', '106b', '106d', '106long'}
TASKS = H3 | {'101a', '101b', '101d', '101long', '103a', '108a', '108long'}

def validate_contract(task, receipt):
    if task not in TASKS:
        raise ValueError('Unknown task')
    dim = 56 if task in H3 else 26
    if receipt['task'] != task or len(receipt['joint_names']) != dim:
        raise ValueError('Task/joint contract mismatch')
    if len(set(receipt['joint_names'])) != dim:
        raise ValueError('Duplicate joints')
    if receipt['hand'] != ('h3' if task in H3 else 'h2'):
        raise ValueError('Hand mismatch')
    if receipt['color'] != ('legacy_bgr' if task == '109' else 'rgb'):
        raise ValueError('Color mismatch')
    return dim

def image_from_raw_rgb(raw, task):
    if task not in TASKS:
        raise ValueError('Unknown task')
    raw = np.asarray(raw)
    if raw.dtype != np.uint8 or raw.shape != (720, 1280, 3):
        raise ValueError('Expected raw uint8 RGB HWC 720x1280')
    # Caller must supply RAW RGB, never an already-swapped policy tensor.
    channels = raw[..., ::-1].copy() if task == '109' else raw
    im = Image.fromarray(channels).resize((384, 216), Image.Resampling.BILINEAR)
    im = ImageOps.expand(im, border=(0, 4, 0, 4), fill=(0, 0, 0))
    return np.ascontiguousarray((np.asarray(im, dtype=np.float32) / 127.5 - 1.).transpose(2, 0, 1))

def _affine(stats):
    lo = np.asarray(stats['min'], dtype=np.float32)
    hi = np.asarray(stats['max'], dtype=np.float32)
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or (hi < lo).any():
        raise ValueError('Invalid minmax statistics')
    span = np.where(hi - lo < 1e-4, 2., hi - lo)
    offset = np.where(np.asarray(stats["max"]) - lo < 1e-4, -lo, -1. - lo * 2 / span)
    return 2 / span, offset

def normalize_state(state, stats):
    scale, offset = _affine(stats)
    state = np.asarray(state, dtype=np.float32)
    if state.shape != scale.shape or not np.isfinite(state).all():
        raise ValueError('Invalid native state')
    lo = np.asarray(stats["min"], dtype=np.float32)
    span = np.asarray(stats["max"], dtype=np.float32) - lo
    span = np.where(span < 1e-4, 2., span)
    return np.clip(state * 2 / span + offset, -5., 5.).astype(np.float32)

def denormalize_actions(actions, stats):
    scale, offset = _affine(stats)
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != len(scale) or not np.isfinite(actions).all():
        raise ValueError('Invalid action chunk')
    result = (actions - offset) / scale
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite denormalized actions')
    return result.astype(np.float32)
