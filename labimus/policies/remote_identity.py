"""Checkpoint identity for trusted native services; no model/runtime imports.

The server rehashes native artifacts before loading. The client pins the resulting
identity on its action connection. This is not authentication of a hostile server.
"""
from __future__ import annotations

from pathlib import Path
import re

from labimus.training.checkpoint_acceptance import canonical_joints, digest, validate_acceptance

IDENTITY_FIELDS = (
    'schema_version', 'model_family', 'source_revision', 'training_steps', 'tuning_mode',
    'joint_names', 'action_semantics', 'joint_unit', 'camera_names', 'control_frequency_hz',
    'prediction_horizon', 'parameter_precision', 'compute_precision',
    'artifacts_sha256', 'normalization_sha256', 'plan_sha256',
)


def validate_expected_id(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('remote_checkpoint_id must be a lowercase SHA256 identity')
    return value


def build_identity(run, checkpoint, family):
    record = validate_acceptance(Path(run).expanduser().absolute())
    if record['model_family'] != family:
        raise ValueError('Loaded model family differs from checkpoint integrity record')
    expected = Path(run).expanduser().absolute() / record['model_path']
    if Path(checkpoint).expanduser().resolve() != expected.resolve():
        raise ValueError('Loaded checkpoint path differs from checkpoint integrity record')
    body = {key: record[key] for key in _identity_fields(record) if key in record}
    # Integrity records and the wire identity have independent version numbers.
    # Older accepted runs already carry the explicit H3 contract in schema 1.
    if 'robot_control_contract' in record:
        body.update(schema_version=2, robot_control_contract=record['robot_control_contract'])
        if body['joint_names'] != _contract_joint_names(body):
            raise ValueError('Accepted checkpoint joints differ from control contract')
        plan = record.get('plan', {})
        seeds = [section['seed'] for name in ('tuning', 'training_spec')
                 if isinstance(section := plan.get(name), dict) and 'seed' in section]
        if 'training_seed' in record:
            seeds.append(record['training_seed'])
        if seeds:
            if any(type(seed) is not int or seed < 0 or seed != seeds[0] for seed in seeds):
                raise ValueError('Invalid or contradictory training seed declarations')
            body.update(schema_version=3, training_seed=seeds[0])
    body.update(artifacts_sha256=digest(record['files']), normalization_sha256=record['normalization']['sha256'])
    return {**body, 'checkpoint_id': digest(body)}


def _identity_fields(value):
    version = value.get('schema_version') if isinstance(value, dict) else None
    fields = list(IDENTITY_FIELDS)
    if version in (2, 3):
        fields.append('robot_control_contract')
    if version == 3:
        fields.append('training_seed')
    return fields


def _contract_joint_names(value):
    version = value['schema_version']
    if version == 1:
        return canonical_joints()
    if version not in (2, 3):
        raise ValueError('Remote checkpoint semantics differ from TianYi2 contract')
    contract = value.get('robot_control_contract')
    if not isinstance(contract, dict):
        raise ValueError('Remote checkpoint hand identity differs from selected policy')
    from benchmark.configs.tianyi2_hands import hand_spec
    schema_id = contract.get('schema_id')
    hand = {'tianyi2_h2_absolute_joint_positions_v1': 'h2',
            'tianyi2_h3_absolute_joint_positions_v1': 'h3'}.get(schema_id)
    if hand is None:
        raise ValueError('Remote checkpoint hand identity differs from selected policy')
    joints = hand_spec(hand)['joint_names']
    if (contract.get('canonical_joint_names') != joints or contract.get('action_dim') != len(joints)
            or (version == 3 and (type(value.get('training_seed')) is not int or value['training_seed'] < 0))):
        raise ValueError('Remote checkpoint hand identity differs from selected policy')
    return joints


def validate_identity(value, family, expected_id):
    validate_expected_id(expected_id)
    fields = _identity_fields(value)
    if not isinstance(value, dict) or set(value) != {*fields, 'checkpoint_id'}:
        raise ValueError('Missing or unsupported remote checkpoint identity')
    body = {key: value[key] for key in fields}
    if value['checkpoint_id'] != expected_id or digest(body) != expected_id:
        raise ValueError('Remote checkpoint identity differs from requested checkpoint')
    if (type(value['schema_version']) is not int or value['schema_version'] not in (1, 2, 3)
        or value['model_family'] != family or value['joint_names'] != _contract_joint_names(value)
        or value['action_semantics'] != 'absolute_joint_position' or value['joint_unit'] != 'rad'
        or value['camera_names'] != ['head'] or value['control_frequency_hz'] != 30):
        raise ValueError('Remote checkpoint semantics differ from TianYi2 contract')
    return dict(value)


def verify_policy_identity(policy, family, expected_id):
    """Verify before reset/action; caller owns a successful policy, failures close it."""
    try:
        validate_expected_id(expected_id)
        metadata = policy.get_server_metadata()
        if not isinstance(metadata, dict):
            raise ValueError('Expected remote server metadata dictionary')
        identity = validate_identity(metadata.get('labimus_checkpoint'), family, expected_id)
        bind = getattr(policy, 'bind_server_identity', None)
        if callable(bind):
            bind(expected_id)
        return {'verified': True, 'checkpoint': identity,
                'inference_options': metadata.get('inference_options', {}),
                'image_preprocessing': metadata.get('image_preprocessing')}
    except BaseException:
        policy.close()
        raise


def validate_result_identity(result, expected_id):
    """Keep the accepted service identity in every completed episode artifact."""
    validate_expected_id(expected_id)
    identity = result.get('remote_identity')
    if not isinstance(identity, dict) or identity.get('verified') is not True:
        raise ValueError('Result is missing verified remote identity')
    if result.get('policy') == 'fastwam_remote_labimus':
        if identity.get('family') != 'fastwam' or identity.get('checkpoint_sha256') != expected_id:
            raise ValueError('Result Fast-WAM checkpoint identity differs')
        for row in result.get('episodes', []):
            if row.get('remote_checkpoint_id') != expected_id or row.get('remote_identity_verified') is not True:
                raise ValueError('Episode Fast-WAM identity differs from requested checkpoint')
        return
    family = {'pi0_remote_labimus': 'pi05', 'gr00t_remote_labimus': 'gr00t',
              'lingbot_remote_labimus': 'lingbot'}.get(result.get('policy'))
    validate_identity(identity.get('checkpoint'), family, expected_id)
    for row in result.get('episodes', []):
        if row.get('remote_checkpoint_id') != expected_id or row.get('remote_identity_verified') is not True:
            raise ValueError('Episode remote identity differs from requested checkpoint')
