"""Read-only checks for native teleoperation replay inputs (no Isaac import)."""
import hashlib
from pathlib import Path


def inspect_trajectory(path, *, hand, task_id=None, expected=None):
    import h5py
    import numpy as np
    path = Path(path).resolve()
    if hand not in ('h2', 'h3'):
        raise ValueError(f'unsupported replay hand: {hand}')
    fingers = 6 if hand == 'h2' else 21
    frames = None
    expected = expected or {}
    matched = []
    claims = {}
    with h5py.File(path, 'r') as demo:
        for key, width in [('arm_left', 7), ('arm_right', 7),
                           ('end_effector_left', fingers), ('end_effector_right', fingers)]:
            name = f'master/{key}_position_align/data'
            if name not in demo:
                raise ValueError(f'missing replay commands: {name}')
            data = demo[name]
            if data.ndim != 2 or data.shape[1] != width:
                raise ValueError(f'replay hand {hand} incompatible with {name}: {data.shape}')
            if not data.shape[0]:
                raise ValueError('empty replay trajectory')
            if frames is not None and frames != data.shape[0]:
                raise ValueError('replay command streams have unequal lengths')
            frames = data.shape[0]
            for start in range(0, frames, 4096):
                if not np.isfinite(data[start:start+4096]).all():
                    raise ValueError('replay commands must be finite')
        fields = {'task_id': 'metadata/tianyi2_task_params/atomic_task',
                  'scene_id': 'metadata/sim_assets',
                  'held_start_reference_sha256': 'metadata/tianyi2_task_params/held_start_reference_sha256'}
        for key, name in fields.items():
            if name not in demo:
                continue
            value = demo[name][()]
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            if not isinstance(value, str):
                raise ValueError(f'invalid replay provenance field: {key}')
            if key == 'scene_id':
                value = value.split(',')[0].split('_')[0]
            claims[key] = value
            wanted = task_id if key == 'task_id' else expected.get(key)
            if wanted is not None:
                if value != wanted:
                    raise ValueError(f'replay provenance {key} mismatch: {value} != {wanted}')
                matched.append(key)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest(), hand=hand,
                frames=frames, action_dim=14+2*fingers,
                provenance={'claims': claims, 'matched_fields': matched,
                            'limitation': 'Metadata checks do not certify scene asset equivalence or trajectory quality'},
                initialization='unchanged_native_bundle')
