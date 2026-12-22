"""Pure, explicit plans for the pinned official OpenPI JAX training path."""
import json
from pathlib import Path

from labimus.training.launcher import _BASE, _integer, _seed, _text
from labimus.training.lerobot_formal import _number

REVISION='215abfb217dbac7d5f1273282331b9b1866c0479'
CONFIG_NAME='pi05_tianyi2_101_a'


def build_openpi_plan(config,root):
    allowed={'policy','profile','tuning_mode','precision','dataset','output','steps','assets_dir',
             'base_params','exp_name','seed','batch_size','num_workers','save_steps','keep_period',
             'log_steps','learning_rate','warmup_steps','decay_steps','end_learning_rate',
             'weight_decay','gradient_clip','resume_from','hand'}
    if config.keys()-allowed:
        raise ValueError(f'Unsupported pi05 formal parameters: {sorted(config.keys()-allowed)}')
    if config.get('tuning_mode')!='dual_lora' or config.get('precision')!='native_bf16':
        raise ValueError('pi05 formal requires explicit dual_lora and native_bf16')
    root=Path(root).resolve()
    def path(value,name):
        return str((root/Path(_text(value,name)).expanduser()).resolve())
    spec={'policy':'pi05','profile':'formal','tuning_mode':'dual_lora','precision':'native_bf16'}
    if 'hand' in config:
        if config['hand'] not in ('h2', 'h3'):
            raise ValueError('pi05 hand must be h2 or h3')
        spec['hand'] = config['hand']
    for key,default in [
        ('dataset',None),('output',None),
        ('assets_dir',_BASE/'lerobot_outputs/pi05_interface_checks/assets'),
        ('base_params',_BASE/'models/openpi-assets/openpi-assets/checkpoints/pi05_base/params')]:
        spec[key]=path(config.get(key,str(default) if default is not None else None),key)
    for key,default,minimum in [('steps',None,1),('batch_size',1,1),('num_workers',0,0),
                                ('save_steps',1000,1),('keep_period',5000,1),('log_steps',100,1),
                                ('warmup_steps',1000,0),('decay_steps',30000,1)]:
        spec[key]=_integer(config.get(key,default),key,minimum)
    spec['seed']=_seed(config.get('seed',42))
    for key,default,allow_zero in [('learning_rate',2.5e-5,False),('end_learning_rate',2.5e-6,True),
                                 ('weight_decay',1e-10,True),('gradient_clip',1.0,False)]:
        spec[key]=_number(config.get(key,default),key,allow_zero)
    if not spec['warmup_steps']<min(spec['steps'],spec['decay_steps']):
        raise ValueError('warmup_steps must be below both steps and decay_steps')
    if spec['end_learning_rate']>spec['learning_rate']:
        raise ValueError('end_learning_rate must not exceed learning_rate')
    exp=_text(config.get('exp_name','formal'),'exp_name')
    if exp in ('.','..') or '/' in exp or '\\' in exp:
        raise ValueError('exp_name must be a single safe directory name')
    spec['exp_name']=exp
    if 'resume_from' in config:
        spec['resume_from']=path(config['resume_from'],'resume_from')
        if Path(spec['output']).is_relative_to(spec['resume_from']):
            raise ValueError('Resume output must be outside the source checkpoint')
    python=str(_BASE/'envs/openpi-pi05/bin/python')
    source=str(_BASE/'models/openpi-official')
    norm=str(Path(spec['assets_dir'])/CONFIG_NAME/Path(spec['dataset']).name/'norm_stats.json')
    plan=dict(argv=[python,'-m','labimus.tools.openpi_formal','--spec-json',json.dumps(spec,sort_keys=True)],
              cwd=str(root),env={'PYTHONPATH':str(root),'PYTHONUNBUFFERED':'1','WANDB_MODE':'disabled',
                  'HF_LEROBOT_HOME':str(Path(spec['dataset']).parent),'HF_HUB_OFFLINE':'1',
                  'HF_DATASETS_OFFLINE':'1','OPENPI_DATA_HOME':str(_BASE/'models/openpi-assets'),
                  'XLA_PYTHON_CLIENT_PREALLOCATE':'false','XLA_PYTHON_CLIENT_MEM_FRACTION':'0.95'},
              policy='pi05',profile='formal',dataset=spec['dataset'],output=spec['output'],
              source={'kind':'git','path':source,'revision':REVISION},
              required_paths=[python,source,spec['dataset'],norm,str(Path(spec['base_params'])/'_METADATA')],
              training_spec=spec,tuning={'mode':'dual_lora','precision':'native_bf16',
                  **{k:spec[k] for k in ['steps','seed','batch_size','num_workers','save_steps','keep_period',
                                        'log_steps','learning_rate','warmup_steps','decay_steps',
                                        'end_learning_rate','weight_decay','gradient_clip']}},
              checkpoint_layout=f"{spec['output']}/{CONFIG_NAME}/{exp}/{spec['steps']-1}",
              limitations=[
                  'Configurable dual-LoRA interface, not full fine-tuning or frozen paper hyperparameters.',
                  'Official BF16 compute/frozen weights, native trainable precision, no EMA; no dtype override.',
                  'Native save_interval is applied to zero-based loop indices; directory9 means10 updates.',
                  'Native resume restores parameters/optimizer/step; same seed regenerates step-folded model RNG.',
                  'DataLoader restarts: exact sample continuation is not supported; keep input data unchanged.',
              ])
    if 'resume_from' in spec:
        plan['required_paths'].append(spec['resume_from'])
        plan['resume']={'mode':'openpi_native_state','checkpoint':spec['resume_from'],
                        'exact_sample_continuation':False}
    return plan
