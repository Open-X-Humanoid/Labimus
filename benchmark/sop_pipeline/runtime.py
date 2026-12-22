"""Adapters for generated bundles. Never replace existing scoring implementations."""
from pathlib import Path
import json
import tomllib
from benchmark.sop_pipeline.task_bundle import load_bundle


def load_evaluation_bundle(path):
    from benchmark.evaluation.eval_tasks import EvalTaskSpec, SopSuccessSpec, RandomizationSpec
    from benchmark.evaluation.sop.protocol_parser import ProtocolParser
    root = Path(path).resolve()
    manifest = load_bundle(root)
    data = json.loads((root/'evaluation.json').read_text())
    success = SopSuccessSpec(**data.pop('sop_success'))
    randomization = RandomizationSpec(**data.pop('randomization', {}))
    spec = EvalTaskSpec(**data, sop_success=success, randomization=randomization)
    protocol = ProtocolParser.parse(tomllib.loads((root/'protocol.toml').read_text()))
    return spec, protocol, manifest


def apply_bundle_arguments(args):
    """Set scene, duration, robot and instruction before the environment is built."""
    path = getattr(args, 'sop_bundle', None)
    if not path: return None
    from benchmark.collection.config_loader import load_task_config
    root = Path(path).resolve()
    spec, protocol, manifest = load_evaluation_bundle(root)
    expected_hand = 'h3' if manifest['robot'] == 'tianyi2_revo3' else 'h2'
    if getattr(args,'atomic_step',None): raise ValueError('bundle contains the complete protocol; do not also select atomic_step')
    for key, expected in [('scene_id',manifest['scene_id']),('episode_length_s',spec.episode_length_s)]:
        supplied = getattr(args,key,None)
        if supplied is not None and supplied != expected: raise ValueError(f'{key} conflicts with frozen bundle')
        setattr(args,key,expected)
    if getattr(args,'language_instruction',None) not in (None,spec.language_instruction): raise ValueError('language_instruction conflicts with bundle')
    args.language_instruction = spec.language_instruction
    args.hand = expected_hand
    args.task = str(root/'scene_catalog.json')
    args.tianyi2_task_name = None
    args.benchmark_task_name = None
    config = load_task_config(root/'collection.toml')
    robot = config.robots[manifest['robot']]
    args.robot_init_position = robot['spawn']['position']
    args.robot_init_orientation = robot['spawn']['orientation_deg']
    if (root/'initial_robot_state.json').is_file():
        if getattr(args,'initial_robot_state_json',None) not in (None,str(root/'initial_robot_state.json')):
            raise ValueError('initial state conflicts with frozen bundle')
        args.initial_robot_state_json = str(root/'initial_robot_state.json')
    args._sop_bundle_protocol = protocol
    args._sop_bundle_manifest = manifest
    args._sop_bundle_spec = spec
    return spec


def validate_runtime_bindings(env, bindings):
    """Validate live entities/joints/bodies/prims without advancing physics."""
    errors=[]
    for step,binding in bindings.items():
        for key in ('asset_name','object_asset_name','robot_asset_name'):
            if key in binding:
                try: env.scene[binding[key]]
                except KeyError: errors.append(f'{step}: missing entity {binding[key]}')
        asset_name=binding.get('asset_name')
        if asset_name:
            try: asset=env.scene[asset_name]
            except KeyError: continue
            for key,finder in [('joint_name','find_joints'),('body_name','find_bodies')]:
                if key in binding:
                    try:
                        ids,_=getattr(asset,finder)(binding[key])
                        if len(ids)==0:errors.append(f'{step}: missing {key} {binding[key]}')
                    except (AttributeError,ValueError) as exc:errors.append(f'{step}: {key}: {exc}')
        if getattr(env.scene,'stage',None) is not None:
            for key in ('object_prim_path','container_prim_path','precision_ref_prim_path'):
                if key in binding:
                    for index in range(env.num_envs):
                        path=binding[key].replace('{ENV_REGEX_NS}',f'/World/envs/env_{index}')
                        prim=env.scene.stage.GetPrimAtPath(path)
                        if not prim or not prim.IsValid():errors.append(f'{step}: missing {key} {path}')
    return errors
