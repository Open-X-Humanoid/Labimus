"""Pure plans for pinned GR00T N1.7 native training, without model imports."""
import json
from pathlib import Path

from labimus.training.launcher import _BASE, _integer, _seed, _text
from labimus.training.lerobot_formal import _number

REVISION = '51d4c89f72fda44cbf77285c6a8114b52676b8a1'


def build_gr00t_plan(config, root):
    allowed = {'policy','profile','tuning_mode','precision','dataset','output','steps',
               'base_model','modality_config','seed','batch_size','num_workers','save_steps',
               'save_total_limit','log_steps','learning_rate','warmup_ratio','weight_decay',
               'gradient_clip','gradient_accumulation','resume_from','hand'}
    if config.keys() - allowed:
        raise ValueError(f'Unsupported GR00T formal parameters: {sorted(config.keys()-allowed)}')
    mode = config.get('tuning_mode')
    if mode not in ('action_head','frozen_diffusion_control'):
        raise ValueError('GR00T requires explicit action_head or frozen_diffusion_control tuning_mode')
    if config.get('precision') != 'native_bf16':
        raise ValueError('GR00T requires native_bf16: native FP32 parameters / BF16 autocast')
    root=Path(root).resolve()
    spec=dict(policy='gr00t',profile='formal',tuning_mode=mode,precision='native_bf16')
    if 'hand' in config:
        if config['hand'] not in ('h2', 'h3'):
            raise ValueError('GR00T hand must be h2 or h3')
        spec['hand'] = config['hand']
    default_modality = (root/'labimus/training/gr00t_tianyi2_modality.py' if spec.get('hand') == 'h3'
                        else root/'IsaacLab-Arena/isaaclab_arena_gr00t/embodiments/tianyi2/modality_config.py')
    def path(value,name):
        return str((root/Path(_text(value,name)).expanduser()).resolve())
    for key,default in [('dataset',None),('output',None),
                        ('base_model',_BASE/'models/GR00T-N1.7-3B'),
                        ('modality_config',default_modality)]:
        spec[key]=path(config.get(key,str(default) if default is not None else None),key)
    if ':' in spec['dataset']:
        raise ValueError('This entrypoint supports one dataset path, not path-separated mixtures')
    for key,default,minimum in [('steps',None,1),('batch_size',1,1),('num_workers',0,0),
                                ('save_steps',config['steps'],1),('save_total_limit',5,1),
                                ('log_steps',10,1),('gradient_accumulation',1,1)]:
        spec[key]=_integer(config.get(key,default),key,minimum)
    spec['seed']=_seed(config.get('seed',42))
    for key,default,zero in [('learning_rate',1e-4,False),('weight_decay',1e-5,True),
                            ('warmup_ratio',0.05,True),('gradient_clip',1.0,False)]:
        spec[key]=_number(config.get(key,default),key,zero)
    if spec['warmup_ratio']>=1 or spec['save_steps']>spec['steps']:
        raise ValueError('warmup_ratio must be below1 and save_steps must not exceed steps')
    if 'resume_from' in config:
        spec['resume_from']=path(config['resume_from'],'resume_from')
        if Path(spec['output']).is_relative_to(spec['resume_from']):
            raise ValueError('Resume output must be outside the source checkpoint')
    python=str(_BASE/'envs/gr00t-n17/bin/python')
    source=str(root/'IsaacLab-Arena/submodules/Isaac-GR00T')
    plan=dict(argv=[python,'-m','labimus.tools.gr00t_formal','--spec-json',json.dumps(spec,sort_keys=True)],
        cwd=str(root),env={'PYTHONPATH':f'{source}:{root / "IsaacLab-Arena"}:{root}',
            'LD_LIBRARY_PATH':str(_BASE/'envs/gr00t-n17/lib/python3.12/site-packages/nvidia/cu13/lib'),
            'PYTHONUNBUFFERED':'1','WANDB_MODE':'disabled','NO_ALBUMENTATIONS_UPDATE':'1',
            'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'},
        policy='gr00t',profile='formal',dataset=spec['dataset'],output=spec['output'],
        source={'kind':'git','path':source,'revision':REVISION},
        required_paths=[python,source,spec['dataset'],spec['modality_config'],
                        str(Path(spec['base_model'])/'config.json')],training_spec=spec,
        tuning={'mode':mode,'precision':'native_bf16','tune_llm':False,'tune_visual':False,
                'tune_projector':True,'tune_vlln':True,'tune_diffusion_model':mode=='action_head',
                'save_only_model':False,'effective_batch_size':spec['batch_size']*spec['gradient_accumulation'],
                **{k:spec[k] for k in ['seed','batch_size','num_workers','steps','save_steps','log_steps',
                   'save_total_limit','learning_rate','warmup_ratio','weight_decay','gradient_clip','gradient_accumulation']}},
        checkpoint_layout=spec['output']+'/checkpoint-<step>', limitations=[
            'Single-GPU native Trainer; batch_size is per forward, effective batch multiplies accumulation.',
            'Native FP32 model parameters with BF16 autocast/TF32; no reduced-precision optimizer or weights.',
            'Full action_head training requires more memory than the local24GiBGPU; GPU acceptance is separate.',
            'Native resume restores model/optimizer/scheduler/RNG; dataset reseeds by seed+step, not exact sampling.',
            'TianYi2 modality supervises 16 action steps in the native 40-step capacity.',
            'Dataset/base are bound by path, not full content hashes; keep inputs unchanged for resume.'])
    if mode=='frozen_diffusion_control':
        plan['limitations'].append('Explicit frozen_diffusion_control diagnostic; not full action_head acceptance or paper baseline.')
    if 'resume_from' in spec:
        plan['required_paths'].append(spec['resume_from'])
        plan['resume']={'mode':'gr00t_native_state','checkpoint':spec['resume_from'],
                        'exact_sample_continuation':False}
    return plan
