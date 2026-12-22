"""Native OpenPI configuration and checkpoint preflight, in the OpenPI environment."""
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil


def build_native_config(spec):
    from openpi.training.optimizer import AdamW,CosineDecaySchedule
    from labimus.policies.openpi_tianyi2_config import build_train_config
    cfg=build_train_config(assets_dir=Path(spec['assets_dir']),output_dir=Path(spec['output']),
                           repo_id=Path(spec['dataset']).name,base_params=spec['base_params'],
                           exp_name=spec['exp_name'],steps=spec['steps'],hand=spec.get('hand', 'h2'))
    return dataclasses.replace(cfg,seed=spec['seed'],batch_size=spec['batch_size'],
        num_workers=spec['num_workers'],save_interval=spec['save_steps'],keep_period=spec['keep_period'],
        log_interval=spec['log_steps'],resume='resume_from' in spec,
        lr_schedule=CosineDecaySchedule(warmup_steps=spec['warmup_steps'],peak_lr=spec['learning_rate'],
                                        decay_steps=spec['decay_steps'],decay_lr=spec['end_learning_rate']),
        optimizer=AdamW(weight_decay=spec['weight_decay'],clip_gradient_norm=spec['gradient_clip']))


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def contract_path(cfg):
    return cfg.checkpoint_dir.parent/f'{cfg.exp_name}.training.json'


def training_contract(spec,cfg):
    from labimus.training.openpi_formal import REVISION
    native=dataclasses.asdict(cfg)
    native['freeze_filter']=repr(cfg.freeze_filter)
    norm=cfg.assets_dirs/cfg.data.repo_id/'norm_stats.json'
    return dict(version=1,openpi_revision=REVISION,spec=dict(spec),native_config=native,
                norm_stats_sha256=file_hash(norm))


def _comparable(contract):
    value=json.loads(json.dumps(contract))
    for key in ['output','exp_name','resume_from']:
        value['spec'].pop(key,None)
    for key in ['checkpoint_base_dir','exp_name','resume']:
        value['native_config'].pop(key,None)
    return value


def _checkpoint_files(checkpoint):
    paths=[]
    for path in sorted(checkpoint.rglob('*')):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError('Checkpoint must contain ordinary local files, not links or special files')
        if path.is_file():paths.append(path)
    return paths


def preflight(spec):
    from labimus.tools.openpi_tianyi2 import _openpi_root,read_training_step
    _openpi_root()
    cfg=build_native_config(spec)
    if spec.get('hand') == 'h3':
        from benchmark.configs.tianyi2_hands import hand_spec
        features = json.loads((Path(spec['dataset']) / 'meta/info.json').read_text())['features']
        for key in ('observation.state', 'action'):
            if features[key]['shape'] != [56] or features[key]['names'] != hand_spec('h3')['joint_names']:
                raise ValueError(f'H3 OpenPI dataset has noncanonical {key} features')
    output=Path(spec['output'])
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing existing output: {output}')
    if not Path(spec['dataset']).is_dir():raise FileNotFoundError(spec['dataset'])
    if not (Path(spec['base_params'])/'_METADATA').is_file():raise FileNotFoundError(spec['base_params'])
    data=cfg.data.create(cfg.assets_dirs,cfg.model)
    if data.norm_stats is None:raise ValueError('Training normalization assets are required')
    current=training_contract(spec,cfg)
    if 'resume_from' not in spec:
        return None
    checkpoint=Path(spec['resume_from']).resolve()
    if not checkpoint.is_dir() or not checkpoint.name.isdigit() or str(int(checkpoint.name))!=checkpoint.name:
        raise ValueError('Resume must name a complete numeric Orbax checkpoint directory')
    index=int(checkpoint.name)
    if index<1:
        raise ValueError('Native OpenPI cannot resume from an experiment containing only checkpoint0')
    source_contract=checkpoint.parent.parent/f'{checkpoint.parent.name}.training.json'
    if source_contract.is_symlink():raise ValueError('Training contract cannot be a symlink')
    saved=json.loads(source_contract.read_text())
    if _comparable(saved)!=_comparable(current):
        raise ValueError('Resume training configuration or normalization assets differ')
    files=_checkpoint_files(checkpoint)
    for name in ['_CHECKPOINT_METADATA','params/_METADATA','train_state/_METADATA',
                 f'assets/{cfg.data.repo_id}/norm_stats.json']:
        if not (checkpoint/name).is_file():raise FileNotFoundError(checkpoint/name)
    norm=checkpoint/'assets'/cfg.data.repo_id/'norm_stats.json'
    current_norm=cfg.assets_dirs/cfg.data.repo_id/'norm_stats.json'
    if json.loads(norm.read_text())!=json.loads(current_norm.read_text()):
        raise ValueError('Checkpoint normalization differs from current training assets')
    step=read_training_step(checkpoint)
    if step!=index+1 or not 0<step<spec['steps']:
        raise ValueError('Checkpoint internal step must match index+1 and be inside original budget')
    return dict(mode='openpi_native_state',checkpoint=str(checkpoint),checkpoint_index=index,
                start_step=step,target_step=spec['steps'],exact_sample_continuation=False,
                source_files=[dict(path=str(p),sha256=file_hash(p)) for p in [*files,source_contract]])


def stage_resume(cfg,evidence):
    """Copy validated native state; never link or modify the source checkpoint."""
    source=Path(evidence['checkpoint'])
    files=_checkpoint_files(source)
    expected={Path(row['path']) for row in evidence['source_files'] if Path(row['path']).is_relative_to(source)}
    if set(files)!=expected:raise ValueError('Resume source files changed after preflight')
    for row in evidence['source_files']:
        if file_hash(row['path'])!=row['sha256']:
            raise ValueError('Resume source changed after preflight')
    destination=cfg.checkpoint_dir/source.name
    destination.parent.mkdir(parents=True,exist_ok=False)
    shutil.copytree(source,destination)
    for row in evidence['source_files']:
        path=Path(row['path'])
        if path.is_relative_to(source) and file_hash(destination/path.relative_to(source))!=row['sha256']:
            raise ValueError('Copied resume state does not match the source checksum')
    return destination
