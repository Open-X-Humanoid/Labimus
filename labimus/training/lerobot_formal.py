"""Configurable native ACT/DP plans; no runtime imports or file writes."""
import json
import math
from pathlib import Path

from labimus.training.launcher import _integer, _seed, _text


def _number(value, name, allow_zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f'{name} must be a finite {"nonnegative" if allow_zero else "positive"} number')
    return float(value)


def build_formal_plan(config, root):
    family = config['policy']
    if family not in ('act', 'dp'):
        raise ValueError(f'formal training is not implemented for {family}')
    common = {'policy','profile','dataset','output','steps','repo_id','episodes','batch_size',
              'num_workers','seed','save_steps','log_steps','tuning_mode','precision',
              'learning_rate','weight_decay','resume_from','image_size'}
    extra = {'backbone_learning_rate','kl_weight'} if family == 'act' else {'warmup_steps','denoising_steps'}
    unknown = config.keys()-common-extra
    if unknown:
        raise ValueError(f'unsupported formal parameters for {family}: {sorted(map(str, unknown))}')
    if config.get('tuning_mode') != 'full_policy':
        raise ValueError('formal ACT/DP requires explicit tuning_mode=full_policy')
    if config.get('precision', 'fp32') != 'fp32':
        raise ValueError('Only explicit fp32/Accelerate no-mixed-precision is currently verified for formal ACT/DP')
    root = Path(root).resolve()
    def path(value, name):
        return str((root/Path(_text(value,name)).expanduser()).resolve())
    dataset = path(config['dataset'], 'dataset')
    output = path(config['output'], 'output')
    repo_id = _text(config.get('repo_id'), 'repo_id')
    steps = _integer(config['steps'], 'steps', 1)
    batch = _integer(config.get('batch_size', 8), 'batch_size', 1)
    workers = _integer(config.get('num_workers', 0), 'num_workers')
    seed = _seed(config.get('seed', 0))
    save = _integer(config.get('save_steps', steps), 'save_steps', 1)
    log = _integer(config.get('log_steps', 100), 'log_steps', 1)
    if save > steps:
        raise ValueError('save_steps must not exceed the total update budget')
    lr = _number(config.get('learning_rate', 1e-5 if family=='act' else 1e-4), 'learning_rate')
    decay = _number(config.get('weight_decay', 1e-4 if family=='act' else 1e-6), 'weight_decay', True)
    episodes = config.get('episodes')
    if 'episodes' in config:
        if not isinstance(episodes,list) or not episodes:
            raise ValueError('episodes must be a nonempty list')
        for episode in episodes:
            _integer(episode,'episode')
        if len(set(episodes)) != len(episodes):
            raise ValueError('episodes must be unique')
        episodes = list(episodes)

    policy = {'type':'act' if family=='act' else 'diffusion', 'device':'cuda',
              'use_amp':False,'push_to_hub':False,'optimizer_lr':lr,'optimizer_weight_decay':decay}
    optimizer = {'type':'adamw' if family=='act' else 'adam', 'lr':lr, 'weight_decay':decay,
                 'grad_clip_norm':10.0,'eps':1e-8,'betas':[0.9,0.999] if family=='act' else [0.95,0.999]}
    scheduler = None
    if family=='act':
        policy.update(optimizer_lr_backbone=_number(config.get('backbone_learning_rate',1e-5),'backbone_learning_rate'),
                      kl_weight=_number(config.get('kl_weight',10.0),'kl_weight',True),
                      chunk_size=100,n_action_steps=100,n_obs_steps=1,temporal_ensemble_coeff=None)
    else:
        warmup = _integer(config.get('warmup_steps',500),'warmup_steps')
        denoising = _integer(config.get('denoising_steps',100),'denoising_steps',1)
        if warmup>=steps or denoising>100:
            raise ValueError('warmup_steps must be below steps; denoising_steps must be <=100')
        policy.update(down_dims=[512,1024,2048],n_obs_steps=2,horizon=16,n_action_steps=8,
                      drop_n_last_frames=7,num_inference_steps=denoising,num_train_timesteps=100,
                      scheduler_name='cosine',scheduler_warmup_steps=warmup,
                      optimizer_betas=[0.95,0.999],optimizer_eps=1e-8)
        scheduler = {'type':'diffuser','name':'cosine','num_warmup_steps':warmup}

    size = None
    if 'image_size' in config:
        from labimus.training.image_contract import image_size
        size = image_size(config['image_size'])
        if family == 'dp':
            policy.update(crop_shape=None, crop_is_random=False)

    python = str(root/'IsaacLab-Arena/.venv/bin/python')
    base = [python,'-m','labimus.tools.lerobot_image_train' if size else 'lerobot.scripts.lerobot_train']
    expected = {'dataset.repo_id':repo_id,'dataset.root':dataset,'dataset.episodes':episodes,
                'steps':steps,'batch_size':batch,'num_workers':workers,'seed':seed,'save_freq':save,
                'log_freq':log,'eval_freq':0,'use_policy_training_preset':True,
                'save_checkpoint':True,'wandb.enable':False,'use_rabc':False,
                'optimizer':optimizer,'scheduler':scheduler,
                **{f'policy.{name}':value for name,value in policy.items()}}
    def encode(value):
        return value if isinstance(value,str) else json.dumps(value,separators=(',',':'))
    args = {'dataset.repo_id':repo_id,'dataset.root':dataset,'output_dir':output,
            'steps':steps,'batch_size':batch,'num_workers':workers,'seed':seed,'save_freq':save,
            'log_freq':log,'eval_freq':0,'save_checkpoint':True,'wandb.enable':False,
            **{f'policy.{name}':value for name,value in policy.items()}}
    if episodes is not None:
        args['dataset.episodes']=episodes
    required = [python,dataset]
    limitations = [
        'Formal configuration interface only; paper hyperparameters and all-task acceptance are not frozen.',
        'Pinned xlerobot or verified public LeRobot 0.4.3; native ACT/DP networks, losses and optimizer presets.',
        'Single-policy FP32 path; temporal structure fixed to ACT100/1/100 or DP16/2/8.',
        'Native resume restores training state but not sampler position; exact sample continuation is not supported.',
    ]
    plan = dict(argv=base+[f'--{key}={encode(value)}' for key,value in args.items()],
                cwd=str(root),env={'PYTHONPATH':str(root),'PYTHONUNBUFFERED':'1','WANDB_MODE':'disabled',
                                   'ACCELERATE_MIXED_PRECISION':'no'},
                policy=family,profile='formal',dataset=dataset,output=output,
                source={'kind':'installed','package':'lerobot','python':python,
                        'revision':'49aaf47c7c753b0d0e2b90d9e7f45648011f91ec'},
                required_paths=required,tuning={'mode':'full_policy','precision':'fp32',
                    'steps':steps,'batch_size':batch,'num_workers':workers,'seed':seed,
                    'save_steps':save,'log_steps':log,'episodes':episodes,'policy':policy,
                    'optimizer':optimizer,'scheduler':scheduler},limitations=limitations,
                checkpoint_layout=output+'/checkpoints/<zero-padded-step>/pretrained_model')
    if size:
        from labimus.training.image_contract import IMAGE_SIZE_ENV
        plan['env'][IMAGE_SIZE_ENV] = json.dumps(size)
        plan['tuning']['image_size'] = size
    if 'resume_from' in config:
        checkpoint = path(config['resume_from'],'resume_from')
        if Path(output).is_relative_to(checkpoint):
            raise ValueError('Resume output must be outside the source checkpoint')
        train_config = str(Path(checkpoint)/'pretrained_model/train_config.json')
        fresh_argv = list(plan['argv'])
        plan['argv'] = base+[f'--config_path={train_config}','--resume=true',f'--output_dir={output}']
        plan['resume'] = {'mode':'native_state','checkpoint':checkpoint,'expected_config':expected,
                          'fresh_argv':fresh_argv,
                          'image_size':size,
                          'exact_sample_continuation':False}
        files = ['pretrained_model/train_config.json','pretrained_model/config.json',
                 'pretrained_model/model.safetensors','pretrained_model/policy_preprocessor.json',
                 'pretrained_model/policy_postprocessor.json','training_state/training_step.json',
                 'training_state/optimizer_state.safetensors','training_state/optimizer_param_groups.json',
                 'training_state/rng_state.safetensors']
        if scheduler is not None:
            files.append('training_state/scheduler_state.json')
        required.extend(str(Path(checkpoint)/name) for name in files)
    return plan
