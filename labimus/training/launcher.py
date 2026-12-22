"""Pure plans for five smoke backends and configurable native ACT/DP training.

This module uses only the standard library. A plan is not a validation of local
files or a successful training run; the CLI performs preflight and execution.
"""
import json
import os
from pathlib import Path

_BASE = Path(os.environ.get('LABIMUS_ROOT', '.'))
_COMMON = {'policy', 'profile', 'dataset', 'output', 'steps'}
_EXTRAS = {
    'act': {'repo_id', 'episodes', 'batch_size', 'num_workers', 'seed', 'save_steps', 'image_size'},
    'dp': {'repo_id', 'episodes', 'batch_size', 'num_workers', 'seed', 'save_steps', 'image_size'},
    'pi05': {'assets_dir', 'base_params', 'exp_name'},
    'gr00t': {'base_model', 'modality_config', 'batch_size', 'num_workers', 'save_steps'},
}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError(f'{name} must be a nonempty string without NUL')
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _seed(value):
    value = _integer(value, 'seed')
    if value >= 2**32:
        raise ValueError('seed must be in the NumPy uint32 range [0, 2**32 - 1]')
    return value


def build_plan(config: dict, root: Path) -> dict:
    """Return a serializable plan without importing models or writing files."""
    if not isinstance(config, dict):
        raise ValueError('training configuration must be a mapping')
    missing = _COMMON - config.keys()
    if missing:
        raise ValueError(f'missing required keys: {sorted(missing)}')
    policy = _text(config['policy'], 'policy')
    if policy not in _EXTRAS:
        raise ValueError(f'unsupported policy: {policy}')
    if config['profile'] != 'smoke':
        if config['profile'] == 'formal':
            if policy == 'pi05':
                from labimus.training.openpi_formal import build_openpi_plan
                return build_openpi_plan(config, root)
            if policy == 'gr00t':
                from labimus.training.gr00t_formal import build_gr00t_plan
                return build_gr00t_plan(config, root)
            from labimus.training.lerobot_formal import build_formal_plan
            return build_formal_plan(config, root)
        raise ValueError('profile must be smoke or formal')
    unknown = config.keys() - _COMMON - _EXTRAS[policy]
    if unknown:
        raise ValueError(f'unsupported keys for {policy}: {sorted(map(str, unknown))}')
    root = Path(root).resolve()

    def path(value, name):
        result = Path(_text(value, name)).expanduser()
        return str((root / result).resolve())

    def item_path(name, default):
        return path(config.get(name, str(default)), name)

    dataset = path(config['dataset'], 'dataset')
    output = path(config['output'], 'output')
    steps = _integer(config['steps'], 'steps', 1)
    env = {'PYTHONPATH': str(root), 'PYTHONUNBUFFERED': '1', 'WANDB_MODE': 'disabled'}
    required = [dataset]
    limitations = ['Smoke profile only; successful process exit is not checkpoint or task-success acceptance.']
    tuning = {'steps': steps}
    layout = output

    if policy in ('act', 'dp'):
        python = str(root / 'IsaacLab-Arena/.venv/bin/python')
        repo_id = _text(config.get('repo_id'), 'repo_id')
        batch = _integer(config.get('batch_size', 1 if policy == 'act' else 4), 'batch_size', 1)
        workers = _integer(config.get('num_workers', 0), 'num_workers')
        seed = _seed(config.get('seed', 0))
        save = _integer(config.get('save_steps', steps), 'save_steps', 1)
        argv = [python, '-m', 'lerobot.scripts.lerobot_train',
                f'--dataset.repo_id={repo_id}', f'--dataset.root={dataset}',
                f'--policy.type={"act" if policy == "act" else "diffusion"}',
                '--policy.device=cuda', '--policy.use_amp=false', '--policy.push_to_hub=false',
                f'--output_dir={output}', f'--steps={steps}', f'--batch_size={batch}',
                f'--num_workers={workers}', f'--seed={seed}', f'--save_freq={save}',
                '--eval_freq=0', '--wandb.enable=false']
        episodes = config.get('episodes')
        if 'episodes' in config:
            if not isinstance(episodes, list) or not episodes:
                raise ValueError('episodes must be a nonempty list of nonnegative integers')
            for episode in episodes:
                _integer(episode, 'episode')
            if len(set(episodes)) != len(episodes):
                raise ValueError('episodes must be unique')
            argv.append('--dataset.episodes=' + json.dumps(episodes, separators=(',', ':')))
        source = {'kind': 'installed', 'package': 'lerobot', 'python': python,
                  'revision': '49aaf47c7c753b0d0e2b90d9e7f45648011f91ec'}
        tuning.update(mode='full_policy', batch_size=batch, num_workers=workers,
                      seed=seed, save_steps=save, episodes=episodes, device='cuda',
                      policy_type='act' if policy == 'act' else 'diffusion', use_amp=False)
        limitations.extend(['Installed LeRobot is the pinned xlerobot fork, not unmodified upstream.',
                            'Episode selection does not recompute dataset normalization statistics.'])
        if policy == 'dp':
            argv += ['--policy.down_dims=[128,256,512]', '--policy.num_inference_steps=10',
                     '--policy.scheduler_warmup_steps=10']
            tuning.update(down_dims=[128, 256, 512], num_inference_steps=10,
                          scheduler_warmup_steps=10, n_obs_steps=2, horizon=16, n_action_steps=8)
            limitations.append('Reduced diffusion architecture for smoke; this is not default-capacity DP.')
        if 'image_size' in config:
            from labimus.training.image_contract import IMAGE_SIZE_ENV, image_size
            size = image_size(config['image_size'])
            argv[2] = 'labimus.tools.lerobot_image_train'
            env[IMAGE_SIZE_ENV] = json.dumps(size)
            tuning['image_size'] = size
            if policy == 'dp':
                argv += ['--policy.crop_shape=null', '--policy.crop_is_random=false']
                tuning.update(crop_shape=None, crop_is_random=False)
        layout = output + '/checkpoints/<zero-padded-step>/pretrained_model'
    elif policy == 'pi05':
        python = str(_BASE / 'envs/openpi-pi05/bin/python')
        assets = item_path('assets_dir', _BASE / 'lerobot_outputs/pi05_interface_checks/assets')
        base = item_path('base_params', _BASE / 'models/openpi-assets/openpi-assets/checkpoints/pi05_base/params')
        experiment = _text(config.get('exp_name', 'smoke'), 'exp_name')
        if '/' in experiment or '\\' in experiment or experiment in ('.', '..'):
            raise ValueError('exp_name must be a single safe directory name')
        source = {'kind': 'git', 'path': str(_BASE / 'models/openpi-official'),
                  'revision': '215abfb217dbac7d5f1273282331b9b1866c0479'}
        argv = [python, '-m', 'labimus.tools.openpi_tianyi2', 'train', '--dataset', dataset,
                '--assets-dir', assets, '--output-dir', output, '--base-params', base,
                '--exp-name', experiment, '--steps', str(steps)]
        env.update(OPENPI_DATA_HOME=str(_BASE / 'models/openpi-assets'),
                   XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='0.95')
        norm = str(Path(assets) / 'pi05_tianyi2_101_a' / Path(dataset).name / 'norm_stats.json')
        required += [assets, norm, base, source['path']]
        tuning.update(mode='dual_lora', batch_size=1, num_workers=0, seed=42,
                      paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora',
                      dtype='bfloat16', action_horizon=50, ema=False, resume=False,
                      assets_dir=assets, repo_id=Path(dataset).name)
        limitations.append('Fixed 101-A LoRA backend; seed, batch and training mode are not configurable; normalization must match the dataset.')
        layout = f'{output}/pi05_tianyi2_101_a/{experiment}/{steps - 1}'
    elif policy == 'gr00t':
        python = str(_BASE / 'envs/gr00t-n17/bin/python')
        upstream = root / 'IsaacLab-Arena/submodules/Isaac-GR00T'
        base = item_path('base_model', _BASE / 'models/GR00T-N1.7-3B')
        modality = item_path('modality_config', root / 'IsaacLab-Arena/isaaclab_arena_gr00t/embodiments/tianyi2/modality_config.py')
        batch = _integer(config.get('batch_size', 1), 'batch_size', 1)
        workers = _integer(config.get('num_workers', 0), 'num_workers')
        save = _integer(config.get('save_steps', steps), 'save_steps', 1)
        source = {'kind': 'git', 'path': str(upstream),
                  'revision': '51d4c89f72fda44cbf77285c6a8114b52676b8a1'}
        env.update(PYTHONPATH=f'{upstream}:{root / "IsaacLab-Arena"}:{root}',
                   LD_LIBRARY_PATH=str(_BASE / 'envs/gr00t-n17/lib/python3.12/site-packages/nvidia/cu13/lib'),
                   NO_ALBUMENTATIONS_UPDATE='1', HF_HUB_OFFLINE='1')
        argv = [python, '-m', 'gr00t.experiment.launch_finetune', '--base-model-path', base,
                '--dataset-path', dataset, '--embodiment-tag', 'NEW_EMBODIMENT',
                '--modality-config-path', modality, '--num-gpus', '1', '--output-dir', output,
                '--max-steps', str(steps), '--save-steps', str(save), '--global-batch-size', str(batch),
                '--dataloader-num-workers', str(workers), '--no-tune-llm', '--no-tune-visual',
                '--tune-projector', '--no-tune-diffusion-model', '--save-only-model']
        required += [base, modality, str(upstream)]
        tuning.update(mode='frozen_diffusion_smoke', tune_llm=False, tune_visual=False,
                      tune_projector=True, tune_diffusion_model=False, tune_vlln=True,
                      batch_size=batch, num_workers=workers, save_steps=save,
                      save_only_model=True, dtype='bfloat16')
        limitations.extend(['No seed option in this backend; VLLN/VL attention remain trainable, not projector-only.',
                            'Model-only checkpoints do not support exact training resume.'])
        layout = output + '/checkpoint-<step>'
    else:
        raise ValueError(f'unsupported policy: {policy}')
    required.insert(0, python)
    return dict(argv=argv, cwd=str(root), env=env, policy=policy, profile='smoke',
                dataset=dataset, output=output, source=source, required_paths=required,
                tuning=tuning, limitations=limitations, checkpoint_layout=layout)
