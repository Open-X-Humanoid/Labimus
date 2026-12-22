"""Native GR00T configuration and complete-state checkpoint handling."""
import copy
import contextlib
import dataclasses
import json
from pathlib import Path
import runpy


def build_native_config(spec):
    """Match pinned launch_finetune, with seed/logging/clipping exposed explicitly."""
    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.finetune_config import FinetuneConfig
    from gr00t.data.embodiment_tags import EmbodimentTag

    # Execute the requested file by absolute path; import_module('modality_config')
    # would silently reuse a different same-named file from sys.modules.
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    original=copy.deepcopy(MODALITY_CONFIGS)
    try:
        MODALITY_CONFIGS.pop(EmbodimentTag.NEW_EMBODIMENT.value,None)
        runpy.run_path(spec['modality_config'])
        cfg=get_default_config()
        modalities=copy.deepcopy(MODALITY_CONFIGS)
    finally:
        MODALITY_CONFIGS.clear()
        MODALITY_CONFIGS.update(original)
    ft=FinetuneConfig(base_model_path=spec['base_model'],dataset_path=spec['dataset'],
        embodiment_tag='NEW_EMBODIMENT',modality_config_path=spec['modality_config'],
        tune_diffusion_model=spec['tuning_mode']=='action_head',
        global_batch_size=spec['batch_size'],dataloader_num_workers=spec['num_workers'],
        learning_rate=spec['learning_rate'],gradient_accumulation_steps=spec['gradient_accumulation'],
        output_dir=spec['output'],save_steps=spec['save_steps'],save_total_limit=spec['save_total_limit'],
        max_steps=spec['steps'],weight_decay=spec['weight_decay'],warmup_ratio=spec['warmup_ratio'],
        resume_from_checkpoint='resume_from' in spec)
    cfg.load_dict({'data':{'download_cache':False,'datasets':[
        {'dataset_paths':[ft.dataset_path],'mix_ratio':1.0,
         'embodiment_tag':EmbodimentTag.resolve(ft.embodiment_tag).value}]}})
    cfg.data.modality_configs=modalities
    if spec.get('hand') == 'h3':
        from benchmark.configs.tianyi2_hands import hand_spec
        features = json.loads((Path(spec['dataset']) / 'meta/info.json').read_text())['features']
        groups = json.loads((Path(spec['dataset']) / 'meta/modality.json').read_text())
        joint_spec = hand_spec('h3')
        expected = {}
        offset = 0
        for name, width in joint_spec['group_sizes'].items():
            expected[name] = {'start': offset, 'end': offset + width}
            offset += width
        for key, kind in (('observation.state', 'state'), ('action', 'action')):
            if features[key]['shape'] != [offset] or features[key]['names'] != joint_spec['joint_names']:
                raise ValueError(f'H3 GR00T dataset has noncanonical {key} features')
            if groups[kind] != expected:
                raise ValueError(f'H3 GR00T dataset has incorrect {kind} group offsets')
        selected = modalities[EmbodimentTag.NEW_EMBODIMENT.value]
        native_order = ['left_arm', 'right_arm', 'left_hand', 'right_hand']
        if any(selected[key].modality_keys != native_order for key in ('state', 'action')):
            raise ValueError('GR00T H3 modality must retain all four groups in native order')
        if min(cfg.model.max_state_dim, cfg.model.max_action_dim) < offset:
            raise ValueError('GR00T native capacity is smaller than 56 joints')

    cfg.load_config_path=None
    for key in ['tune_llm','tune_visual','tune_projector','tune_diffusion_model','state_dropout_prob',
                'random_rotation_angle','color_jitter_params','use_percentiles']:
        setattr(cfg.model,key,getattr(ft,key))
    cfg.model.extra_augmentation_config=None
    cfg.model.load_bf16=False
    cfg.model.reproject_vision=False
    backbone = Path(ft.base_model_path).resolve().parent / 'Cosmos-Reason2-2B'
    cfg.model.model_name = str(backbone) if (backbone / 'config.json').is_file() else 'nvidia/Cosmos-Reason2-2B'
    cfg.model.backbone_trainable_params_fp32=True
    cfg.model.use_relative_action=True
    for key in ['experiment_name','global_batch_size','dataloader_num_workers','learning_rate',
                'gradient_accumulation_steps','output_dir','save_steps','save_total_limit','num_gpus',
                'use_wandb','max_steps','weight_decay','warmup_ratio','wandb_project','save_only_model',
                'resume_from_checkpoint','skip_weight_loading']:
        setattr(cfg.training,key,getattr(ft,key))
    cfg.training.start_from_checkpoint=ft.base_model_path
    cfg.training.optim='adamw_torch'
    cfg.training.logging_steps=spec['log_steps']
    cfg.training.max_grad_norm=spec['gradient_clip']
    for key in ['shard_size','episode_sampling_rate','num_shards_per_epoch','ds_weights_alpha']:
        setattr(cfg.data,key,getattr(ft,key))
    cfg.data.seed=spec['seed']
    return cfg


@contextlib.contextmanager
def native_modalities(cfg):
    """Keep the official registry available to dataset statistics during run()."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    before=copy.deepcopy(MODALITY_CONFIGS)
    try:
        MODALITY_CONFIGS.clear()
        MODALITY_CONFIGS.update(copy.deepcopy(cfg.data.modality_configs))
        yield
    finally:
        MODALITY_CONFIGS.clear()
        MODALITY_CONFIGS.update(before)


def file_hash(path):
    import hashlib
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def training_contract(spec,cfg):
    from gr00t.configs.base_config import _build_safe_tree
    from labimus.training.gr00t_formal import REVISION
    return dict(version=1,gr00t_revision=REVISION,spec=dict(spec),
                native_config=_build_safe_tree(dataclasses.asdict(cfg)),
                modality_sha256=file_hash(spec['modality_config']))


def _native_comparable(native):
    from gr00t.configs.base_config import Config, _build_safe_tree
    from gr00t.data.types import ModalityConfig, ActionConfig, ActionRepresentation, ActionType, ActionFormat
    value=copy.deepcopy(native)
    # run() applies native validation before saving: it strips unrelated robot
    # configs and fills default action representations. Normalize that subtree
    # with the same validator, while retaining every other field for comparison.
    validated=Config().load_dict(copy.deepcopy(native))
    # Config.load_dict does not reconstruct nested modality dataclasses. The
    # safe YAML writer serializes enums by value, whereas ModalityConfig's raw
    # dict parser expects enum names, so restore typed ActionConfig explicitly.
    for modalities in validated.data.modality_configs.values():
        for name,raw in list(modalities.items()):
            item=copy.deepcopy(raw)
            if item.get('action_configs') is not None:
                item['action_configs']=[ActionConfig(**dict(a,rep=ActionRepresentation(a['rep']),
                    type=ActionType(a['type']),format=ActionFormat(a['format']))) for a in item['action_configs']]
            modalities[name]=ModalityConfig(**item)
    validated.validate()
    value['data']['modality_configs']=_build_safe_tree(dataclasses.asdict(validated))['data']['modality_configs']
    for name in ['output_dir','experiment_name','resume_from_checkpoint']:
        value['training'].pop(name,None)
    return value


def _comparable(contract):
    value=copy.deepcopy(contract)
    for key in ['output','resume_from']:
        value['spec'].pop(key,None)
    value['native_config']=_native_comparable(value['native_config'])
    return value


def checkpoint_files(checkpoint):
    paths=[]
    for path in sorted(checkpoint.rglob('*')):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('Checkpoint must contain ordinary files, not links or special files')
        if path.is_file():
            paths.append(path)
    return paths


def inspect_checkpoint(checkpoint,steps,*,allow_final=False):
    """Check native layout and step metadata; does not unpickle arbitrary input."""
    checkpoint=Path(checkpoint)
    files=checkpoint_files(checkpoint)
    for name in ['trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth',
                 'training_args.bin','config.json','processor_config.json','statistics.json',
                 'experiment_cfg/config.yaml']:
        if not (checkpoint/name).is_file():
            raise FileNotFoundError(checkpoint/name)
    index=checkpoint/'model.safetensors.index.json'
    if index.is_file():
        weight_map=json.loads(index.read_text())['weight_map']
        if not isinstance(weight_map,dict) or not weight_map:
            raise ValueError('Checkpoint weight index is empty or malformed')
        for name in set(weight_map.values()):
            if not isinstance(name,str) or Path(name).name!=name or not (checkpoint/name).is_file():
                raise ValueError('Checkpoint weight shard is missing or outside the checkpoint')
    elif not (checkpoint/'model.safetensors').is_file():
        raise FileNotFoundError(checkpoint/'model.safetensors')
    state=json.loads((checkpoint/'trainer_state.json').read_text())
    step=state.get('global_step')
    if (type(step) is not int or step<=0 or checkpoint.name!=f'checkpoint-{step}'
        or step>steps or (not allow_final and step==steps) or state.get('max_steps')!=steps):
        raise ValueError('Checkpoint step must match directory and original training budget')
    return step,files


def preflight(spec):
    import os
    import torch
    import yaml
    output=Path(spec['output'])
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing existing output: {output}')
    if int(os.environ.get('WORLD_SIZE','1'))!=1:
        raise ValueError('This entrypoint is validated for single-GPU launches only')
    if torch.cuda.device_count()>1:
        raise ValueError('Select one visible GPU with CUDA_VISIBLE_DEVICES; implicit DataParallel is unsupported')
    if not Path(spec['dataset']).is_dir():
        raise FileNotFoundError(spec['dataset'])
    if not (Path(spec['base_model'])/'config.json').is_file():
        raise FileNotFoundError(spec['base_model'])
    cfg=build_native_config(spec)
    current=training_contract(spec,cfg)
    if 'resume_from' not in spec:
        return None
    cp=Path(spec['resume_from']).resolve()
    source_contract=cp.parent/'labimus_training.json'
    if source_contract.is_symlink():
        raise ValueError('Training contract cannot be a symlink')
    saved=json.loads(source_contract.read_text())
    if _comparable(saved)!=_comparable(current):
        raise ValueError('Resume training configuration or modality differs')
    step,files=inspect_checkpoint(cp,spec['steps'])
    native=yaml.safe_load((cp/'experiment_cfg/config.yaml').read_text())
    if _native_comparable(native)!=_native_comparable(current['native_config']):
        raise ValueError('Native checkpoint configuration differs from requested training')
    model=json.loads((cp/'config.json').read_text())
    for key in ['tune_llm','tune_visual','tune_projector','tune_diffusion_model','tune_vlln','load_bf16']:
        if model.get(key) is not getattr(cfg.model,key):
            raise ValueError(f'Checkpoint model conflicts with {key}')
    return dict(mode='gr00t_native_state',checkpoint=str(cp),start_step=step,
                target_step=spec['steps'],exact_sample_continuation=False,
                sampler_seed=spec['seed']+step,
                source_files=[dict(path=str(p),sha256=file_hash(p)) for p in [*files,source_contract]])


def stage_resume(spec,evidence):
    import shutil
    source=Path(evidence['checkpoint'])
    expected={Path(row['path']) for row in evidence['source_files'] if Path(row['path']).is_relative_to(source)}
    if set(checkpoint_files(source))!=expected:
        raise ValueError('Resume source files changed after preflight')
    for row in evidence['source_files']:
        if file_hash(row['path'])!=row['sha256']:
            raise ValueError('Resume source changed after preflight')
    output=Path(spec['output'])
    output.mkdir(parents=True,exist_ok=False)
    destination=output/source.name
    shutil.copytree(source,destination)
    for row in evidence['source_files']:
        path=Path(row['path'])
        if path.is_relative_to(source) and file_hash(destination/path.relative_to(source))!=row['sha256']:
            raise ValueError('Copied state differs from the source checksum')
    return destination
