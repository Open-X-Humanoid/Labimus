"""Versioned artifact integrity, separate from native manifests and GPU acceptance.

This reads native metadata and hashes files; it does not load tensors, unpickle
optimizer state, rerun inference, or certify training quality.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

from labimus.training.checkpoint_manifest import _sha256

NAME = 'labimus_checkpoint.json'
REVISIONS = dict(act='49aaf47c7c753b0d0e2b90d9e7f45648011f91ec',dp='49aaf47c7c753b0d0e2b90d9e7f45648011f91ec',
    pi05='215abfb217dbac7d5f1273282331b9b1866c0479',gr00t='51d4c89f72fda44cbf77285c6a8114b52676b8a1')



def canonical_joints(action_dim=26):
    from benchmark.configs.tianyi2_hands import hand_for_action_dim, hand_spec
    return list(hand_spec(hand_for_action_dim(action_dim))['joint_names'])


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def regular_path(root,name,*,directory=False):
    root=Path(root)
    if root.is_symlink():raise ValueError('Run root cannot be a symlink')
    if not isinstance(name,str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError(f'Unsafe artifact reference: {name!r}')
    path=root
    for part in Path(name).parts:
        path=path/part
        if path.is_symlink():raise ValueError(f'Artifact reference traverses a symlink: {name}')
    if not path.resolve().is_relative_to(root.resolve()):raise ValueError('Artifact escapes run')
    if not (path.is_dir() if directory else path.is_file()):raise FileNotFoundError(path)
    return path


def read(path):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,dict):raise ValueError(f'Expected JSON object: {path}')
    return value


def _files(root,checkpoint):
    result=[]
    for path in sorted(checkpoint.rglob('*')):
        if path.is_symlink():raise ValueError(f'Checkpoint link is unsupported: {path}')
        if path.is_dir():continue
        if not path.is_file():raise ValueError('Checkpoint contains a special file')
        # Runtime inference evidence is a separate gate from the immutable
        # training artifact set.
        if path==checkpoint/'inference_validation.json':continue
        result.append(path.relative_to(root).as_posix())
    return result


def _weights(checkpoint,require):
    index=checkpoint/'model.safetensors.index.json'
    if index.is_file():
        require('model.safetensors.index.json');mapping=read(index).get('weight_map')
        if not isinstance(mapping,dict) or not mapping:raise ValueError('Empty weight index')
        for name in set(mapping.values()):require(name)
    else:require('model.safetensors')


def _lerobot(root,plan,steps):
    family=plan['policy'];parent=regular_path(root,'checkpoints',directory=True)
    matches=[p for p in parent.iterdir() if p.name.isdigit() and int(p.name)==steps]
    if len(matches)!=1:raise ValueError('Expected one final native checkpoint directory')
    cp=regular_path(root,matches[0].relative_to(root).as_posix(),directory=True)
    def require(name):return regular_path(cp,name)
    for name in ['training_step.json','optimizer_state.safetensors','optimizer_param_groups.json','rng_state.safetensors']:
        require('training_state/'+name)
    if read(require('training_state/training_step.json')).get('step')!=steps:raise ValueError('Saved step differs')
    model=regular_path(cp,'pretrained_model',directory=True)
    _weights(model,lambda name:regular_path(model,name))
    cfg=read(regular_path(model,'config.json'));train=read(regular_path(model,'train_config.json'))
    expected='act' if family=='act' else 'diffusion'
    if cfg.get('type',expected)!=expected or train.get('policy',{}).get('type')!=expected:
        raise ValueError('Checkpoint model family differs')
    if train.get('steps')!=steps:raise ValueError('Saved training budget differs')
    for key,value in plan['tuning']['policy'].items():
        if key!='type' and cfg.get(key)!=value:raise ValueError(f'Saved policy setting differs: {key}')
    for key in ['optimizer','scheduler']:
        if train.get(key)!=plan['tuning'][key]:raise ValueError(f'Saved {key} differs')
    if train.get('scheduler') is not None:require('training_state/scheduler_state.json')
    action_shape = cfg.get('output_features',{}).get('action',{}).get('shape')
    if (action_shape not in ([26], [56])
        or cfg.get('input_features',{}).get('observation.state',{}).get('shape') != action_shape
        or {k for k in cfg['input_features'] if k.startswith('observation.images.')}!={'observation.images.head'}):
        raise ValueError('Expected matching canonical 26D or 56D/head model inputs and outputs')
    contract_details = {}
    if action_shape == [56]:
        native = read(regular_path(model, 'labimus_manifest.json'))
        contract = native.get('robot_control_contract')
        if (not isinstance(contract, dict)
                or contract.get('schema_id') != 'tianyi2_h3_absolute_joint_positions_v1'
                or contract.get('action_dim') != 56
                or contract.get('canonical_joint_names') != canonical_joints(56)):
            raise ValueError('H3 checkpoint requires its canonical robot control contract')
        contract_details['robot_control_contract'] = contract
    norms=[]
    for kind,registry in [('pre','normalizer_processor'),('post','unnormalizer_processor')]:
        processor=read(regular_path(model,f'policy_{kind}processor.json'))
        if kind=='pre':
            from labimus.training.image_contract import validate_saved_image_contract
            validate_saved_image_contract(processor,{**cfg,'type':expected},plan['tuning'].get('image_size'))
        items=processor.get('steps',[])
        matched=[item for item in items if item.get('registry_name')==registry]
        if len(matched)!=1 or not matched[0].get('state_file'):raise ValueError('Missing normalization state')
        # All processor state references must be local and included, not only the normalizer.
        for item in items:
            if 'state_file' in item:regular_path(model,item['state_file'])
        norms.append(regular_path(model,matched[0]['state_file']).relative_to(root).as_posix())
    return cp,model,norms,dict(prediction_horizon=cfg['chunk_size'] if family=='act' else cfg['horizon'],
        execution_horizon=cfg['n_action_steps'],parameter_precision='float32',compute_precision='float32',**contract_details),[]


def _native(root,plan,steps):
    family=plan['policy'];result=read(regular_path(root,'training_result.json'))
    if result.get('final_step')!=steps:raise ValueError('Native final step differs')
    named=Path(result['checkpoint'])
    if not named.is_absolute() or not named.is_relative_to(root):raise ValueError('Checkpoint must be inside run')
    cp=regular_path(root,named.relative_to(root).as_posix(),directory=True)
    extras=['training_result.json']
    def require(name):return regular_path(cp,name)
    if family=='pi05':
        if str(cp)!=plan['checkpoint_layout'] or cp.name!=str(steps-1):raise ValueError('OpenPI checkpoint index differs')
        manifest=read(require('labimus_manifest.json'))
        if manifest.get('step')!=steps or manifest.get('openpi_revision')!=REVISIONS[family]:raise ValueError('OpenPI step/source differs')
        contract=manifest.get('contract',{})
        model_config=manifest.get('model_config',{})
        action_dim=contract.get('action_dim')
        mc_dim=model_config.get('action_dim',action_dim)
        valid_mc=(mc_dim in (26,32) if action_dim==26 else mc_dim==56)
        if (contract.get('model_family')!='pi05' or action_dim not in (26,56)
                or not valid_mc or contract.get('action_horizon')!=50):
            raise ValueError('OpenPI model contract differs')
        if (contract.get('joint_names')!=canonical_joints(action_dim)
            or contract.get('action_mode')!='absolute_joint_position'
            or contract.get('control_frequency_hz')!=30):raise ValueError('OpenPI action semantics differ')
        if action_dim==56:
            if plan['training_spec'].get('control_schema_id')!='tianyi2_h3_absolute_joint_positions_v1':
                raise ValueError('OpenPI training spec does not declare the H3 control schema')
            from benchmark.configs.tianyi2_hands import hand_spec
            robot_contract=contract.get('robot_control_contract')
            expected=hand_spec('h3')
            groups={}
            offset=0
            for name,width in expected['group_sizes'].items():
                groups[name]=expected['joint_names'][offset:offset+width]
                offset+=width
            if not isinstance(robot_contract,dict):
                raise ValueError('OpenPI H3 robot control contract is missing')
            unsigned={key:value for key,value in robot_contract.items() if key!='sha256'}
            if (robot_contract.get('schema_version')!=1
                    or robot_contract.get('schema_id')!='tianyi2_h3_absolute_joint_positions_v1'
                    or robot_contract.get('action_dim')!=56
                    or robot_contract.get('joint_unit')!='rad'
                    or robot_contract.get('state_semantics')!='measured_joint_position'
                    or robot_contract.get('master_semantics')!='absolute_joint_position_target'
                    or robot_contract.get('canonical_joint_names')!=expected['joint_names']
                    or robot_contract.get('joint_groups')!=groups
                    or robot_contract.get('simulation_joint_names')!=groups['left_arm']+groups['right_arm']+groups['left_hand']+groups['right_hand']
                    or robot_contract.get('sha256')!=digest(unsigned)):
                raise ValueError('OpenPI H3 robot control contract differs')
            if (manifest.get('trainable_projection_changed') is True
                    and (root/'initial_projection.npy').exists()):
                projection=regular_path(root,'initial_projection.npy')
                extras.append(projection.relative_to(root).as_posix())
        for part in ['params','train_state']:
            for name in ['_METADATA','manifest.ocdbt']:require(part+'/'+name)
        # Use the pinned backend's TensorStore to follow OCDBT references, without
        # loading model arrays. A file inventory alone cannot find already-missing shards.
        python=Path(plan['argv'][0])
        if not python.is_absolute() or not python.is_file():raise ValueError('OpenPI verifier needs its backend interpreter')
        probe=subprocess.run([str(python),'-m','labimus.training.verify_orbax_layout',str(cp)],
            cwd=Path(__file__).resolve().parents[2],capture_output=True,text=True,timeout=60,
            env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[2]),
                 'JAX_PLATFORMS':'cpu','CUDA_VISIBLE_DEVICES':''})
        if probe.returncode:raise ValueError('Incomplete or invalid Orbax references: '+probe.stderr.strip())
        require('_CHECKPOINT_METADATA')
        norm=require('assets/'+manifest['asset_id']+'/norm_stats.json')
        if _sha256(norm)!=manifest.get('norm_stats_sha256'):raise ValueError('OpenPI normalization differs')
        contract_path=cp.parent.with_suffix('.training.json')
        regular_path(root,contract_path.relative_to(root).as_posix())
        if _sha256(contract_path)!=manifest.get('training_contract_sha256'):raise ValueError('OpenPI training contract differs')
        extras.append(contract_path.relative_to(root).as_posix())
        details=dict(prediction_horizon=50,execution_horizon=50,
                     parameter_precision='native_mixed_float32_bfloat16',compute_precision='bfloat16')
        if action_dim==56:details['robot_control_contract']=contract['robot_control_contract']
    elif family=='gr00t':
        if cp.name!=f'checkpoint-{steps}':raise ValueError('Native checkpoint directory step differs')
        state_files=['optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin']
        for name in state_files:
            require(name)
        state=read(require('trainer_state.json'))
        if state.get('global_step')!=steps or state.get('max_steps')!=steps:raise ValueError('Native saved step/budget differs')
        cfg=read(require('config.json'));_weights(cp,require)
        if cfg.get('model_type')!='Gr00tN1d7' or cfg.get('load_bf16') is not False:raise ValueError('GR00T model contract differs')
        for key in ['tune_llm','tune_visual','tune_projector','tune_vlln','tune_diffusion_model']:
            if cfg.get(key)!=plan['tuning'][key]:raise ValueError(f'GR00T tuning differs: {key}')
        processor=read(require('processor_config.json'))['processor_kwargs']
        modalities=processor['modality_configs']['new_embodiment']
        indices=modalities['action']['delta_indices']
        if indices!=list(range(16)) or modalities['video']['modality_keys']!=['head']:
            raise ValueError('GR00T effective action/video modalities differ')
        groups=['left_arm','right_arm','left_hand','right_hand']
        if any(modalities.get(k,{}).get('modality_keys')!=groups for k in ['state','action']):
            raise ValueError('GR00T state/action modalities differ from TianYi2')
        representations=modalities['action'].get('action_configs',[])
        if len(representations)!=4 or any(a.get('rep')!='ABSOLUTE' or a.get('type')!='NON_EEF' for a in representations):
            raise ValueError('GR00T action representations differ')
        require('experiment_cfg/config.yaml')
        contract_path=regular_path(root,'labimus_training.json');extras.append('labimus_training.json')
        norm=require('statistics.json')
        details=dict(prediction_horizon=16,execution_horizon=16,model_capacity=cfg['action_horizon'],
                     parameter_precision='float32',compute_precision='bfloat16')
        schema_id=plan.get('control_schema_id',plan['training_spec'].get('control_schema_id'))
        if schema_id is not None:
            import math
            from benchmark.configs.tianyi2_hands import hand_spec
            hand={'tianyi2_h2_absolute_joint_positions_v1':'h2',
                  'tianyi2_h3_absolute_joint_positions_v1':'h3'}.get(schema_id)
            if hand is None:raise ValueError('Unknown GR00T control schema')
            expected=hand_spec(hand)
            contract=read(contract_path).get('dataset_control',{}).get('robot_control_contract',{})
            if (contract.get('schema_id')!=schema_id or contract.get('action_dim')!=expected['action_dim']
                or contract.get('canonical_joint_names')!=expected['joint_names']
                or plan['training_spec'].get('control_schema_id',schema_id)!=schema_id):
                raise ValueError('GR00T saved control contract differs from requested hand')
            statistics=read(norm).get('new_embodiment',{})
            for kind in ('state','action'):
                for group,width in expected['group_sizes'].items():
                    for key in ('mean','std','min','max','q01','q99'):
                        values=statistics.get(kind,{}).get(group,{}).get(key)
                        if (not isinstance(values,list) or len(values)!=width
                            or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)):
                            raise ValueError('GR00T statistics differ from control contract')
            details['robot_control_contract']=contract
    else:
        raise ValueError(f'Unsupported native checkpoint family: {family}')
    saved=read(contract_path)
    if saved.get('spec')!=plan['training_spec']:raise ValueError('Saved native training spec differs from launch plan')
    return cp,cp,[norm.relative_to(root).as_posix()],details,extras


def inspect_run(plan):
    from labimus.training.verify_installed import PUBLIC_LEROBOT_REVISION

    root=Path(plan['output'])
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():raise ValueError('Expected absolute regular run directory')
    family=plan['policy'];steps=plan.get('tuning',{}).get('steps')
    revision = plan.get('source', {}).get('revision')
    allowed_revisions = {REVISIONS[family]} if family in REVISIONS else set()
    if family in ('act', 'dp'):
        allowed_revisions.add(PUBLIC_LEROBOT_REVISION)
    if plan.get('profile') != 'formal' or type(steps) is not int or steps < 1 or revision not in allowed_revisions:
        raise ValueError('Unsupported formal training plan')
    cp,model,norms,details,extras=(_lerobot if family in ('act','dp') else _native)(root,plan,steps)
    names=sorted(set(_files(root,cp)+extras))
    hashes={name:_sha256(regular_path(root,name)) for name in names}
    normalization={name:hashes[name] for name in sorted(norms)}
    return dict(schema_version=2 if 'robot_control_contract' in details else 1,artifact_kind='labimus_checkpoint_integrity',model_family=family,
        source_revision=revision,training_steps=steps,tuning_mode=plan['tuning']['mode'],
        checkpoint=cp.relative_to(root).as_posix(),model_path=model.relative_to(root).as_posix(),
        joint_names=canonical_joints(details.get('robot_control_contract', {}).get('action_dim',26)),
        action_semantics='absolute_joint_position',joint_unit='rad',camera_names=['head'],control_frequency_hz=30,
        contract_basis='declared TianYi2 interface; dataset label provenance is not audited here',
        normalization=dict(kind='native_saved_files',files=normalization,sha256=digest(normalization)),
        files=hashes,plan=plan,plan_sha256=digest(plan),**details,model_verified=False,
        checks=dict(native_layout='passed',file_integrity='passed',model_reload='not_run',
                    adapter='not_run',training_resume='not_run',task_success='not_run'))


def write_acceptance(plan):
    root=Path(plan['output']);target=root/NAME
    if target.exists() or target.is_symlink():raise FileExistsError(target)
    manifest=inspect_run(plan)
    with target.open('x') as stream:stream.write(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    return target


def _legacy_pi05_contract(saved, actual):
    contract=saved.get('robot_control_contract')
    if not isinstance(contract,dict):return None
    schema_id=contract.get('schema_id')
    hand={'tianyi2_h2_absolute_joint_positions_v1':'h2'}.get(schema_id)
    if hand is None:raise ValueError('Legacy pi05 control contract is unsupported')
    from benchmark.configs.tianyi2_hands import hand_spec
    spec=hand_spec(hand);names=spec['joint_names'];sizes=spec['group_sizes'];groups={}
    offset=0
    for key in ('left_arm','left_hand','right_arm','right_hand'):
        width=sizes[key];groups[key]=names[offset:offset+width];offset+=width
    expected=dict(schema_version=1,schema_id=schema_id,joint_unit='rad',
        state_semantics='measured_joint_position',master_semantics='absolute_joint_position_target',
        action_dim=spec['action_dim'],joint_groups=groups,canonical_joint_names=names,
        simulation_joint_names=groups['left_arm']+groups['right_arm']+groups['left_hand']+groups['right_hand'])
    expected['sha256']=digest(expected)
    declared=saved.get('plan',{}).get('training_spec',{}).get('control_schema_id')
    if (contract!=expected or declared not in (None,schema_id)
            or actual.get('model_family')!='pi05' or actual.get('joint_names')!=names
            or saved.get('joint_names')!=names):
        raise ValueError('Legacy pi05 control contract is inconsistent with the checkpoint')
    return contract


def validate_acceptance(run):
    root=Path(run);saved=read(regular_path(root,NAME))
    if saved.get('artifact_kind')!='labimus_checkpoint_integrity' or saved.get('schema_version') not in (1,2):
        raise ValueError('Unsupported integrity record')
    if saved.get('plan',{}).get('output')!=str(root):raise ValueError('Integrity record belongs to another run')
    actual=inspect_run(saved['plan'])
    # Released runs used integrity v1 with the same explicit control contract.
    # Normalize only that version label; every payload/hash/contract still matches.
    if saved['schema_version']==1 and actual['schema_version']==2 and 'robot_control_contract' in saved:
        actual={**actual,'schema_version':1}
    elif saved['schema_version']==1 and actual['schema_version']==1 and saved.get('model_family')=='pi05':
        contract=_legacy_pi05_contract(saved,actual)
        if contract is not None:actual={**actual,'robot_control_contract':contract}
    if saved!=actual:raise ValueError('Checkpoint integrity record is stale or inconsistent')
    return actual
