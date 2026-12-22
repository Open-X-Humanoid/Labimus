"""Pinned OpenPI TianYi2 train/serve entry point; run in its isolated uv environment."""
import argparse
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess

REVISION = '215abfb217dbac7d5f1273282331b9b1866c0479'


def _restore_subset(path, item):
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from flax.traverse_util import flatten_dict
    checkpointer = ocp.PyTreeCheckpointer()
    try:
        metadata = checkpointer.metadata(path)
        available = flatten_dict(metadata.tree)
        missing = set(flatten_dict(item)) - set(available)
        if missing:
            raise ValueError(f'Checkpoint keys missing: {sorted(missing)}')
        args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), item)
        return checkpointer.restore(path, item=item, transforms={}, restore_args=args)
    finally:
        checkpointer.close()


def read_training_step(checkpoint):
    import numpy as np
    restored = _restore_subset(Path(checkpoint) / 'train_state', {'step': np.array(0, dtype=np.int32)})
    return int(restored['step'])


def check_training_log(path, steps):
    records = {}
    for index, text in re.findall(r'Step (\d+): ([^\r\n]+)', Path(path).read_text()):
        values = dict(re.findall(r'(loss|grad_norm|param_norm)=([^,\s]+)', text))
        if set(values) != {'loss', 'grad_norm', 'param_norm'}:
            raise ValueError('Incomplete training metrics')
        metrics = {key: float(value) for key, value in values.items()}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError('Training metrics must be finite')
        records[int(index)] = metrics
    if sorted(records) != list(range(steps)):
        raise ValueError(f'Expected all {steps} logged steps, got {sorted(records)}')
    return records


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _openpi_root():
    from openpi.training import config
    root = Path(config.__file__).resolve().parents[3]
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError(f'Expected OpenPI {REVISION}, found {revision}')
    subprocess.run(['git', '-C', str(root), 'diff', '--exit-code', '--quiet', '--', 'src', 'scripts', 'packages'], check=True)
    return root


def _projection(params, *, dimension=32):
    import numpy as np
    import orbax.checkpoint as ocp
    with ocp.PyTreeCheckpointer() as reader:
        leaf = reader.metadata(params)['params']['action_out_proj']['kernel']
    value = np.zeros((1024, dimension), dtype=np.float32)
    wrapped = isinstance(leaf, dict) and set(leaf) == {'value'}
    item = {'params': {'action_out_proj': {'kernel': {'value': value} if wrapped else value}}}
    restored = _restore_subset(params, item)['params']['action_out_proj']['kernel']
    return restored['value'] if wrapped else restored


def train(cfg, base_params):
    root = _openpi_root()
    if cfg.checkpoint_dir.exists():
        raise FileExistsError(cfg.checkpoint_dir)
    if not (base_params / '_METADATA').is_file():
        raise FileNotFoundError(f'Missing local base parameters: {base_params}')
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data.norm_stats is None:
        raise ValueError('Compute and verify TianYi2 normalization statistics before training')
    log = Path(cfg.checkpoint_base_dir) / f'{cfg.name}-{cfg.exp_name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f'Training log: {log}', flush=True)
    with log.open('x') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        spec = importlib.util.spec_from_file_location('labimus_official_openpi_train', root / 'scripts/train.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main(cfg)
    verify_training(cfg, base_params)


def verify_training(cfg, base_params):
    import numpy as np
    _openpi_root()
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    log = Path(cfg.checkpoint_base_dir) / f'{cfg.name}-{cfg.exp_name}.log'
    metrics = check_training_log(log, cfg.num_train_steps)
    checkpoint = cfg.checkpoint_dir / str(cfg.num_train_steps - 1)
    step = read_training_step(checkpoint)
    if step != cfg.num_train_steps:
        raise ValueError(f'Checkpoint state step {step} != {cfg.num_train_steps}')
    before, after = _projection(base_params), _projection(checkpoint / 'params')
    if not np.isfinite(after).all() or np.array_equal(before, after):
        raise ValueError('Trainable action projection did not update to finite values')
    norm_path = checkpoint / 'assets' / data.asset_id / 'norm_stats.json'
    from labimus.tools.openpi_formal import validate_saved_normalization
    validate_saved_normalization(norm_path, cfg.assets_dirs / data.asset_id / 'norm_stats.json')
    manifest = {'openpi_revision': REVISION, 'model_config': dataclasses.asdict(cfg.model),
                'contract': cfg.policy_metadata, 'step': step, 'asset_id': data.asset_id,
                'norm_stats_sha256': _hash(norm_path), 'base_params': str(base_params),
                'trainable_projection_changed': True, 'metrics': metrics}
    with (checkpoint / 'labimus_manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified checkpoint: {checkpoint}', flush=True)


_LEGACY_H3_ASSETS = {
    'tianyi2_109_pi05_h3_20261019_v1_train',
    'tianyi2_106_A_from_ABCD_qc20261019_v1_train',
    'tianyi2_106_B_atomic_standalone_qc20261022_v1_train',
    'tianyi2_106_D_atomic_standalone_qc20261023_v1_train',
    'tianyi2_106_ABCD_concat_exploratory_qc20261016_v1_train',
}


def _is_legacy_h3_manifest(manifest, cfg):
    """Recognize only the frozen 56-DoF π0.5 H3 artifacts."""
    from benchmark.configs.tianyi2_hands import hand_spec
    from labimus.training.checkpoint_acceptance import digest

    if manifest.get('asset_id') not in _LEGACY_H3_ASSETS:
        return False
    expected_model = dataclasses.asdict(cfg.model)
    legacy_model = manifest.get('model_config')
    if not isinstance(legacy_model, dict):
        return False
    expected_model.update(action_dim=56, max_token_len=256)
    if legacy_model != expected_model:
        return False

    joints = hand_spec('h3')['joint_names']
    groups = {'left_arm': joints[:7], 'left_hand': joints[7:28],
              'right_arm': joints[28:35], 'right_hand': joints[35:]}
    control = dict(schema_version=1,
        schema_id='tianyi2_h3_absolute_joint_positions_v1', joint_unit='rad',
        state_semantics='measured_joint_position',
        master_semantics='absolute_joint_position_target', action_dim=56,
        joint_groups=groups, canonical_joint_names=joints,
        simulation_joint_names=groups['left_arm'] + groups['right_arm'] +
            groups['left_hand'] + groups['right_hand'])
    control['sha256'] = digest(control)
    expected_contract = dict(schema_version=2, embodiment='tianyi2', model_family='pi05',
        action_dim=56, action_horizon=50,
        joint_order=['left_arm_7', 'left_hand_21', 'right_arm_7', 'right_hand_21'],
        joint_names=joints, action_mode='absolute_joint_position',
        control_frequency_hz=30, robot_control_contract=control)
    return manifest.get('contract') == expected_contract


def configure_legacy_h3(cfg, manifest):
    """Build the native serving config for a strictly recognized legacy H3 checkpoint."""
    if not _is_legacy_h3_manifest(manifest, cfg):
        raise ValueError('Checkpoint is not a recognized frozen legacy H3 artifact')
    model = dataclasses.replace(cfg.model, action_dim=56, max_token_len=256)
    return dataclasses.replace(cfg, model=model, policy_metadata=manifest['contract'])


def validate_checkpoint(checkpoint, cfg):
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint / 'labimus_manifest.json').read_text())
    legacy_h3 = _is_legacy_h3_manifest(manifest, cfg)
    if manifest['openpi_revision'] != REVISION or (
            manifest['model_config'] != dataclasses.asdict(cfg.model) and not legacy_h3):
        raise ValueError('Checkpoint OpenPI version/model configuration mismatch')
    if (manifest['contract'] != cfg.policy_metadata and not legacy_h3) or (
            manifest['asset_id'] != cfg.data.repo_id and not legacy_h3):
        raise ValueError('Checkpoint TianYi2 contract/asset mismatch')
    if (checkpoint / 'model.safetensors').exists():
        raise ValueError('This entry point expects the verified JAX checkpoint format')
    norm_path = checkpoint / 'assets' / manifest['asset_id'] / 'norm_stats.json'
    if _hash(norm_path) != manifest['norm_stats_sha256']:
        raise ValueError('Checkpoint normalization checksum mismatch')
    if read_training_step(checkpoint) != manifest['step'] or manifest['step'] < 1:
        raise ValueError('Checkpoint training step mismatch')
    return manifest


def serve(cfg, checkpoint, host, port, validation_noise_seed=None):
    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    _openpi_root()
    validate_checkpoint(checkpoint, cfg)
    sample_kwargs = None
    if validation_noise_seed is not None:
        sample_kwargs = {'noise': np.random.default_rng(validation_noise_seed).standard_normal((1, 50, 32)).astype(np.float32)}
    policy = create_trained_policy(cfg, checkpoint, sample_kwargs=sample_kwargs)
    warmup = policy.infer({'state': np.zeros(26, dtype=np.float32),
                          'images': {'camera_head': np.zeros((3, 224, 224), dtype=np.uint8)},
                          'prompt': 'Open the right door of the electronic balance.'})
    if warmup['actions'].shape != (50, 26) or not np.isfinite(warmup['actions']).all():
        raise ValueError('Model warmup produced invalid actions')
    metadata = dict(cfg.policy_metadata, validation_noise_seed=validation_noise_seed,
                    checkpoint_manifest_sha256=_hash(Path(checkpoint) / 'labimus_manifest.json'))
    print(f'Validated model ready on {host}:{port}', flush=True)
    WebsocketPolicyServer(policy, host=host, port=port, metadata=metadata).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'verify-training', 'serve', 'check-checkpoint'])
    parser.add_argument('--dataset', type=Path, default=Path(os.environ.get('LABIMUS_DATA_ROOT', './data')) / 'pi05_dataset')
    parser.add_argument('--assets-dir', type=Path, default=Path(os.environ.get('LABIMUS_ASSETS_ROOT', './assets')) / 'openpi')
    parser.add_argument('--output-dir', type=Path, default=Path('./outputs/pi05_run'))
    parser.add_argument('--base-params', type=Path, default=Path(os.environ.get('LABIMUS_CKPT_ROOT', './checkpoints')) / 'pi05_base/params')
    parser.add_argument('--exp-name', default='smoke')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--validation-noise-seed', type=int)
    args = parser.parse_args()
    os.environ['HF_LEROBOT_HOME'] = str(args.dataset.resolve().parent)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
    os.environ.setdefault('HF_DATASETS_CACHE', './outputs/openpi')
    os.environ.setdefault('OPENPI_DATA_HOME', './outputs/openpi')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from labimus.policies.openpi_tianyi2_config import build_train_config
    cfg = build_train_config(assets_dir=args.assets_dir, output_dir=args.output_dir,
                             repo_id=args.dataset.name, base_params=str(args.base_params),
                             exp_name=args.exp_name, steps=args.steps)
    if args.mode == 'train':
        train(cfg, args.base_params)
    elif args.mode == 'verify-training':
        verify_training(cfg, args.base_params)
    else:
        if args.checkpoint is None:
            parser.error('--checkpoint is required')
        if args.mode == 'serve':
            serve(cfg, args.checkpoint, args.host, args.port, args.validation_noise_seed)
        else:
            _openpi_root()
            print(json.dumps(validate_checkpoint(args.checkpoint, cfg), indent=2))


if __name__ == '__main__':
    main()
