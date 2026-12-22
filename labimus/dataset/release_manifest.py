"""Freeze QC inputs and split by source layout, never by frames.

A release separates acquisition mode from task identity. Raw files remain
unaltered. This module does not claim that QC or next-state labels establish
controller-command correctness.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from benchmark.configs.tianyi2_hands import hand_spec


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def assign_splits(rows, *, train, val, seed):
    """A stable hashed ordering, with each layout indivisible.

    For now reject repeated layouts instead of silently overshooting requested
    episode counts. Additional takes require an explicit selection policy.
    """
    if train < 1 or val < 0 or len(rows) < train + val:
        raise ValueError('Insufficient episodes for positive train/val counts')
    for key in ('file', 'sha256', 'trajectory_sha256', 'layout_id'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {key}; refuse ambiguous split')
    ranked = sorted(rows, key=lambda r: (digest([seed, r['layout_id']]), r['file']))
    return [{**r, 'split': 'train' if i < train else 'val' if i < train + val else 'reserve'}
            for i, r in enumerate(ranked)]


def _text(node):
    v = node[()]
    return v.decode('utf-8') if isinstance(v, bytes) else str(v)


def _workflow_boundary_indices(assembly, frames):
    starts = []
    end = 0
    for stage in assembly["stages"]:
        start, stop = stage["start_frame"], stage["end_frame_exclusive"]
        if type(start) is not int or type(stop) is not int or start != end or stop - start < 2:
            raise ValueError("Workflow stage ranges must be contiguous and contain at least two frames")
        starts.append(start)
        end = stop
    boundaries = [start - 1 for start in starts[1:]]
    if not boundaries or end != frames or assembly["boundary_next_state_action_indices"] != boundaries:
        raise ValueError("Workflow boundary indices do not match the recorded stage ranges")
    return boundaries


def inspect_source(path, *, task_name, scene_component, hand='h2', atomic_task=None):
    import h5py
    import numpy as np
    from labimus.dataset.converter_lerobot import build_order1_action
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f'Require a regular QC file: {p}')
    before = p.stat()
    with h5py.File(p, 'r') as f:
        meta = f['metadata']
        if _text(meta['tianyi2_task_name']) != task_name or _text(meta['data_type']) != 'sim':
            raise ValueError(f'Wrong task/type: {p}')
        if atomic_task is not None and _text(meta['tianyi2_task_params/atomic_task']) != atomic_task:
            raise ValueError(f'Wrong atomic task: {p}')
        scene = _text(meta['tianyi2_task_params/layout_json_path'])
        if scene_component not in Path(scene).parts:
            raise ValueError(f'Wrong acquisition scene namespace: {scene}')
        assets = _text(meta['sim_assets'])
        layout_id = assets.split(',', 1)[0]
        if not p.name.startswith(layout_id + '-'):
            raise ValueError(f'Filename/source layout mismatch: {p}')
        joint_spec = hand_spec(hand)
        joints = build_order1_action(f['puppet'], hand=hand)
        if joints.ndim != 2 or joints.shape[1] != joint_spec['action_dim'] or len(joints) < 2 or not np.isfinite(joints).all():
            raise ValueError(f'Invalid {hand} trajectory: {p}')
        frames = len(joints)
        if len(f['camera_observations/color_images/camera_head']) != frames or int(meta['trajectory_length'][()]) != frames:
            raise ValueError(f'Camera/trajectory frame counts differ: {p}')
        clock = np.asarray(f['camera_observations/timestamp'])
        if clock.shape != (frames,) or not np.isfinite(clock).all() or not np.isin(np.diff(clock), [33, 34]).all():
            raise ValueError(f'Expected strictly increasing 30 Hz millisecond camera timestamps: {p}')
        for stream in ('puppet', 'master'):
            for key, width in (('arm_left_position_align', 7), ('end_effector_left_position_align', joint_spec['hand_dof']),
                               ('arm_right_position_align', 7), ('end_effector_right_position_align', joint_spec['hand_dof'])):
                group = f[stream][key]
                values = np.asarray(group['data'])
                if values.shape != (frames, width) or not np.isfinite(values).all() or not np.array_equal(np.asarray(group['timestamp']), clock):
                    raise ValueError(f'Aligned stream shape/values/timestamps differ: {p}:{stream}/{key}')
        color = _text(f['camera_color_channel/camera_head']).lower()
        if color != 'bgr':
            raise ValueError(f'Camera encoding requires explicit review: {color}')
        row = dict(file=p.name, source_path=str(p.absolute()), layout_id=layout_id,
                   scene_reference=scene, source_task=task_name,
                   source_instruction=_text(meta['language_instruction']),
                   collection_time=_text(meta['collection_time']), frames_raw=frames,
                   frames_exported=frames - 1, camera_declared=color,
                   trajectory_sha256=hashlib.sha256(joints.tobytes()).hexdigest())
        if 'public_workflow_assembly' in meta:
            assembly = json.loads(_text(meta['public_workflow_assembly']))
            row['boundary_next_state_action_indices'] = _workflow_boundary_indices(assembly, frames)
    row.update(sha256=sha256(p), bytes=before.st_size)
    after = p.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Source changed during inventory: {p}')
    return row


def freeze(source, output, *, dataset_id, task_name, scene_component, instruction,
           acquisition_mode, image_decode, train=100, val=20, seed=1, hand='h2', atomic_task=None, training_order=None):
    if image_decode not in ('opencv_bgr_to_rgb', 'legacy_cv2_payload_as_sensor_rgb'):
        raise ValueError('Explicit audited image decode required')
    if acquisition_mode not in ('atomic_standalone', 'long_horizon_segment', 'full_workflow_single_recording'):
        raise ValueError('Explicit acquisition mode required')
    if not re.fullmatch(r'[a-zA-Z0-9_]+', dataset_id) or acquisition_mode not in dataset_id:
        raise ValueError('Dataset ID must include acquisition mode')
    if not instruction.strip():
        raise ValueError('Empty instruction')
    source, output = Path(source).absolute(), Path(output)
    if source.name != '通过':
        raise ValueError('Source must be the explicit QC-passed directory')
    paths = sorted(source.glob('*.hdf5'))
    failed = source.parent / '不通过'
    conflicts = {p.name for p in paths} & {p.name for p in failed.glob('*.hdf5')}
    if conflicts:
        raise ValueError(f'Conflicting QC decisions: {sorted(conflicts)}')
    rows = [inspect_source(p, task_name=task_name, scene_component=scene_component, hand=hand, atomic_task=atomic_task) for p in paths]
    rows = assign_splits(rows, train=train, val=val, seed=seed)
    if training_order is not None:
        order = [
            (row['file'], row['sha256'])
            for row in json.loads(Path(training_order).read_text())
            if row['split'] == 'train'
        ]
        by_key = {(row['file'], row['sha256']): row for row in rows if row['split'] == 'train'}
        if len(order) != len(by_key) or set(order) != by_key.keys():
            raise ValueError('Training order must match all assigned training trajectories and their hashes')
        rows = [by_key[key] for key in order] + [row for row in rows if row['split'] != 'train']

    manifest = dict(schema_version=1, dataset_id=dataset_id, acquisition_mode=acquisition_mode,
                    source_qc_directory=str(source), task_name=task_name, scene_component=scene_component,
                    instruction=instruction, instruction_override=True, split_seed=seed,
                    split_algorithm='sha256([seed, layout_id]); indivisible unique layouts',
                    counts={split: sum(r['split'] == split for r in rows) for split in ('train', 'val', 'reserve')}, action_semantics='next_state_proxy',
                    image_decode=image_decode, output_image_color='rgb', image_provenance='source metadata bgr; encoder revision not independently established',
                    normalization_fit_split='train', fps=30, hand=hand, episodes=rows)
    if atomic_task is not None:
        manifest['atomic_task'] = atomic_task
    manifest['manifest_sha256'] = digest(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return manifest


def load_manifest(path):
    m = json.loads(Path(path).read_text())
    payload = {k: v for k, v in m.items() if k != 'manifest_sha256'}
    if digest(payload) != m.get('manifest_sha256'):
        raise ValueError('Frozen manifest hash differs')
    return m


def snapshot(manifest_path, destination):
    m = load_manifest(manifest_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    raw = destination / 'raw'; raw.mkdir()
    # An interrupted directory has no READY marker and is never reused silently.
    for row in m['episodes']:
        src, target = Path(row['source_path']), raw / row['file']
        if sha256(src) != row['sha256']:
            raise ValueError(f'QC source changed after freeze: {src}')
        shutil.copyfile(src, target)
        if sha256(target) != row['sha256']:
            raise ValueError(f'Snapshot copy mismatch: {target}')
    shutil.copyfile(manifest_path, destination / 'manifest.json')
    (destination / 'RAW_READY.json').write_text(json.dumps({'manifest_sha256': m['manifest_sha256'], 'episodes': len(m['episodes'])}, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('freeze')
    for name in ('source', 'output', 'dataset-id', 'task-name', 'scene-component', 'instruction', 'acquisition-mode', 'image-decode'):
        f.add_argument('--'+name, required=True)
    f.add_argument('--hand', choices=('h2', 'h3'), default='h2')
    f.add_argument('--atomic-task')
    f.add_argument('--training-order', type=Path, help='Original manifest to preserve training episode order')
    f.add_argument('--train', type=int, default=100);f.add_argument('--val', type=int, default=20);f.add_argument('--seed', type=int, default=1)
    s = sub.add_parser('snapshot');s.add_argument('--manifest', required=True);s.add_argument('--destination', required=True)
    a = vars(p.parse_args()); command = a.pop('command')
    if command == 'freeze':
        result = freeze(**a); print(json.dumps({'dataset_id':result['dataset_id'], 'counts':result['counts'], 'manifest_sha256':result['manifest_sha256']}))
    else: snapshot(a['manifest'], a['destination'])

if __name__ == '__main__': main()
