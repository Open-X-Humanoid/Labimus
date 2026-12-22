"""Publish validated H2/H3 LeRobot splits from an immutable release snapshot.

This validates a file-format conversion, not native training or task success.
Raw recordings and manifest are never changed; reserve episodes are not exported.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from benchmark.configs.tianyi2_hands import hand_spec
from labimus.dataset.converter_lerobot import extract_episode_frames

IMAGE = 'observation.images.head'
IMAGE_DECODES = ('opencv_bgr_to_rgb', 'legacy_cv2_payload_as_sensor_rgb')


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _raw_path(root, row):
    path = root / 'raw' / row['file']
    if (root/'raw').is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f'Raw snapshot must be a regular local file: {path}')
    return path


def _check_sources(root, manifest):
    for row in manifest['episodes']:
        path = _raw_path(root, row)
        if _sha(path) != row['sha256']:
            raise ValueError(f'Raw snapshot SHA256 changed: {row["file"]}')


def _manifest(root):
    path = root/'manifest.json'
    if path.is_symlink():
        raise ValueError('Release manifest must not be a symlink')
    data = path.read_bytes()
    from labimus.dataset.release_manifest import load_manifest, assign_splits
    value = load_manifest(path)
    if (not isinstance(value, dict) or value.get('action_semantics') != 'next_state_proxy'
            or value.get('image_decode') not in IMAGE_DECODES):
        raise ValueError('Only next_state_proxy and an explicit supported image_decode are supported')
    if not isinstance(value.get('dataset_id'), str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value['dataset_id']):
        raise ValueError('dataset_id must be a simple nonempty identifier')
    if not isinstance(value.get('instruction'), str) or not value['instruction'].strip():
        raise ValueError('A nonempty explicit instruction is required')
    hand_spec(value.get('hand', 'h2'))
    episodes = value.get('episodes')
    if not isinstance(episodes, list) or not episodes:
        raise ValueError('Release episodes must be a nonempty list')
    names = set()
    for row in episodes:
        if not isinstance(row, dict):
            raise ValueError('Episode must be a mapping')
        name = row.get('file')
        if (not isinstance(name, str) or Path(name).name != name or name in ('.', '..')
                or not name or '/' in name or '\\' in name or name in names):
            raise ValueError('Episode file must be a unique basename')
        names.add(name)
        if row.get('split') not in ('train', 'val', 'reserve'):
            raise ValueError('Unsupported split')
        if not isinstance(row.get('layout_id'), str) or not row['layout_id'].strip():
            raise ValueError('Every episode requires a layout_id')
        if type(row.get('frames_raw')) is not int or row['frames_raw'] < 2:
            raise ValueError('frames_raw must be an integer >=2')
        if not isinstance(row.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', row['sha256']):
            raise ValueError('Episode requires a lowercase SHA256')
    if any(not any(row['split'] == split for row in episodes) for split in ('train',)):
        raise ValueError('Both train and val must contain episodes')
    counts = value.get('counts')
    seed = value.get('split_seed')
    if (not isinstance(counts, dict) or type(seed) is not int or seed < 0
            or any(type(counts.get(split)) is not int or counts[split] < (1 if split == 'train' else 0) for split in ('train', 'val'))):
        raise ValueError('Frozen counts and split_seed are required')
    for split in ('train', 'val', 'reserve'):
        if counts.get(split, 0) != sum(row['split'] == split for row in episodes):
            raise ValueError('Frozen split counts differ')
    if any(not isinstance(row.get('trajectory_sha256'), str)
           or not re.fullmatch('[0-9a-f]{64}', row['trajectory_sha256']) for row in episodes):
        raise ValueError('Frozen trajectory hashes are required')
    assigned = assign_splits(episodes, train=counts['train'], val=counts['val'], seed=seed)
    split_by_file = {row['file']: row['split'] for row in assigned}
    if any(row['split'] != split_by_file[row['file']] for row in episodes):
        raise ValueError('Episode assignment differs from frozen split algorithm')
    _check_sources(root, value)
    return value, hashlib.sha256(data).hexdigest()


def _frames(root, row, image_decode, hand):
    dim = hand_spec(hand)['action_dim']
    frames = extract_episode_frames(str(_raw_path(root, row)), hand=hand)
    if image_decode == 'legacy_cv2_payload_as_sensor_rgb':
        # Legacy payload stores sensor RGB as if it were BGR; undo the old
        # extractor's conversion exactly once. Published images are standard RGB.
        for frame in frames:
            frame['image'] = frame['image'][..., ::-1].copy()
    elif image_decode != 'opencv_bgr_to_rgb':
        raise ValueError('Unsupported explicit image_decode')
    if len(frames) != row['frames_raw'] - 1:
        raise ValueError(f'Raw frame count differs: {row["file"]}')
    for frame in frames:
        for key in ('state', 'action'):
            vector = frame[key]
            if vector.shape != (dim,) or vector.dtype != np.float32 or not np.isfinite(vector).all():
                raise ValueError(f'Expected finite float32 {hand} {dim}-dimensional joints')
        image = frame['image']
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or min(image.shape) < 1:
            raise ValueError('Expected RGB uint8 HWC image')
    trajectory = np.concatenate([np.stack([frame['state'] for frame in frames]), frames[-1]['action'][None]], axis=0)
    if hashlib.sha256(trajectory.tobytes()).hexdigest() != row['trajectory_sha256']:
        raise ValueError('Raw trajectory differs from frozen trajectory hash')
    if _sha(_raw_path(root, row)) != row['sha256']:
        raise ValueError('Raw snapshot changed during extraction')
    return frames


def _convert_split(root, output, manifest, split, *, image_writer_threads=4):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    hand = manifest.get('hand', 'h2')
    joints = hand_spec(hand)['joint_names']
    rows = [row for row in manifest['episodes'] if row['split'] == split]
    repo_id = f"tianyi2/{manifest['dataset_id']}_{split}"
    dataset = None
    metadata = []
    try:
        for index, row in enumerate(rows):
            frames = _frames(root, row, manifest['image_decode'], hand)  # Exceptions are fatal; no episode is skipped.
            if dataset is None:
                height, width = frames[0]['image'].shape[:2]
                dataset = LeRobotDataset.create(repo_id=repo_id, fps=30, root=str(output), use_videos=False,
                    image_writer_threads=image_writer_threads,
                    features={IMAGE: {'dtype': 'image', 'shape': (3, height, width), 'names': ['channels', 'height', 'width']},
                              'observation.state': {'dtype': 'float32', 'shape': (len(joints),), 'names': joints},
                              'action': {'dtype': 'float32', 'shape': (len(joints),), 'names': joints}})
            for frame in frames:
                dataset.add_frame({IMAGE: frame['image'], 'observation.state': frame['state'],
                                   'action': frame['action'], 'task': manifest['instruction']})
            dataset.save_episode()
            metadata.append(dict(episode_id=index, task_id=repo_id, workflow_id=None, step_id=None,
                step_start_frame=0, step_end_frame=len(frames)-1, boundary_snapshot=None,
                source_file=str(_raw_path(root, row)), source_sha256=row['sha256'],
                layout_id=row['layout_id'], action_semantics='next_state_proxy', image_decode=manifest['image_decode'], saved_image_color='RGB'))
    finally:
        if dataset is not None:
            dataset.stop_image_writer()
            dataset.finalize()
    (output/'canonical_metadata.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in metadata))


def _validate_split(root, output, manifest, split):
    import pyarrow.dataset as arrow_dataset
    import pyarrow.parquet as pq
    from PIL import Image

    hand = manifest.get('hand', 'h2')
    joints = hand_spec(hand)['joint_names']
    expected = [row for row in manifest['episodes'] if row['split'] == split]
    info = json.loads((output/'meta/info.json').read_text())
    count = sum(row['frames_raw']-1 for row in expected)
    if (info.get('codebase_version') != 'v3.0' or info.get('fps') != 30
            or info.get('total_episodes') != len(expected) or info.get('total_frames') != count):
        raise ValueError('LeRobot version, frequency or total counts differ')
    for key in ('action', 'observation.state'):
        if info['features'][key]['shape'] != [len(joints)] or info['features'][key]['names'] != joints:
            raise ValueError('LeRobot canonical joint feature differs')
    tasks = pq.read_table(output/'meta/tasks.parquet').to_pylist()
    task_map = {int(row['task_index']): row['__index_level_0__'] for row in tasks}
    if not task_map or any(text != manifest['instruction'] for text in task_map.values()):
        raise ValueError('LeRobot language override differs')
    canonical = [json.loads(line) for line in (output/'canonical_metadata.jsonl').read_text().splitlines()]
    if len(canonical) != len(expected):
        raise ValueError('Canonical episode count differs')
    data = arrow_dataset.dataset(output/'data', format='parquet')
    if data.count_rows() != count:
        raise ValueError('Parquet frame count differs')
    for index, source in enumerate(expected):
        frames = _frames(root, source, manifest['image_decode'], hand)
        metadata = canonical[index]
        if (metadata['episode_id'] != index or metadata['source_file'] != str(_raw_path(root, source))
                or metadata['source_sha256'] != source['sha256']):
            raise ValueError('Canonical source identity differs')
        table = data.to_table(filter=arrow_dataset.field('episode_index') == index).sort_by('frame_index')
        if table.num_rows != len(frames) or table['frame_index'].to_pylist() != list(range(len(frames))):
            raise ValueError('Episode frame count/order differs')
        for key, source_key in (('observation.state', 'state'), ('action', 'action')):
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            if not np.array_equal(values, np.stack([frame[source_key] for frame in frames])):
                raise ValueError('Parquet numeric values differ from raw next-state proxy')
        if any(task_map.get(task) != manifest['instruction'] for task in table['task_index'].to_pylist()):
            raise ValueError('Per-frame language differs')
        for encoded, frame in zip(table[IMAGE].to_pylist(), frames, strict=True):
            with Image.open(io.BytesIO(encoded['bytes'])) as image:
                if not np.array_equal(np.asarray(image.convert('RGB')), frame['image']):
                    raise ValueError('Saved image differs from explicit OpenCV RGB decode')
    return {'episodes': len(expected), 'frames': count}


def _tree_hashes(root):
    hashes = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Staged dataset contains a symlink')
        if path.is_file():
            if path.name.endswith('.lock'):
                raise ValueError('Staged dataset contains an intermediate lock')
            hashes[path.relative_to(root).as_posix()] = _sha(path)
    return hashes


def convert_release(root, *, scratch_root=None, image_writer_threads=4):
    """Convert root/manifest.json + raw/ to root/lerobot/{train,val} atomically."""
    if type(image_writer_threads) is not int or image_writer_threads < 0:
        raise ValueError('image_writer_threads must be a nonnegative integer')
    root = Path(root).resolve()
    if scratch_root is not None:
        scratch_root = Path(scratch_root).resolve()
        scratch_root.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(root/'WITHDRAWN.json'):
        raise ValueError('Refusing withdrawn release')
    output = root/'lerobot'
    if os.path.lexists(output):
        raise FileExistsError(f'Refusing existing output: {output}')
    manifest, manifest_sha = _manifest(root)
    lock = root/'.lerobot-convert.lock'
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    stage = None
    publish_stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix='.lerobot-stage-', dir=scratch_root if scratch_root is not None else root))
        counts = {}
        for split in ('train', 'val'):
            if not manifest['counts'].get(split, 0): continue
            _convert_split(root, stage/split, manifest, split, image_writer_threads=image_writer_threads)
            counts[split] = _validate_split(root, stage/split, manifest, split)
        _check_sources(root, manifest)
        if os.path.lexists(root/'WITHDRAWN.json'):
            raise ValueError('Release was withdrawn during conversion')
        if _sha(root/'manifest.json') != manifest_sha:
            raise ValueError('Manifest changed during conversion')
        status = dict(status='format_validated', native_training='not_run', dataset_id=manifest['dataset_id'],
                      manifest_file_sha256=manifest_sha, frozen_manifest_sha256=manifest['manifest_sha256'], action_semantics='next_state_proxy',
                      image_decode=manifest['image_decode'], saved_image_color='RGB', splits=counts,
                      reserve_episodes=sum(row['split'] == 'reserve' for row in manifest['episodes']))
        (stage/'conversion.json').write_text(json.dumps(status, indent=2, ensure_ascii=False)+'\n')
        if scratch_root is not None:
            expected_hashes = _tree_hashes(stage)
            publish_stage = Path(tempfile.mkdtemp(prefix='.lerobot-publish-', dir=root))
            shutil.copytree(stage, publish_stage, dirs_exist_ok=True)
            if _tree_hashes(publish_stage) != expected_hashes:
                raise ValueError('Scratch copy file set or SHA256 differs')
        else:
            publish_stage = stage
        # Copy may take time: recheck release identity before the local rename.
        if os.path.lexists(root/'WITHDRAWN.json') or _sha(root/'manifest.json') != manifest_sha:
            raise ValueError('Release changed or was withdrawn before publication')
        if os.path.lexists(output):
            raise FileExistsError(f'Refusing output created during conversion: {output}')
        publish_stage.rename(output)
        return status
    except BaseException as exc:
        for failed in {stage, publish_stage} - {None}:
            if failed.exists():
                (failed/'FAILED.json').write_text(json.dumps({'status': 'not_published', 'error': str(exc)})+'\n')
        raise
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Frozen release directory containing manifest.json and raw/')
    parser.add_argument('--scratch-root', type=Path, help='Write and validate on scratch, then copy/hash to a release-local publication stage')
    parser.add_argument('--image-writer-threads', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(convert_release(args.root, scratch_root=args.scratch_root, image_writer_threads=args.image_writer_threads), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
