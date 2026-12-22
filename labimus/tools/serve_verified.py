"""Serve an integrity-checked formal VLA checkpoint using its native backend.

Run in the corresponding isolated model environment. Binds loopback only;
model loading, inference, transforms and dtypes are the existing native paths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from labimus.policies.remote_identity import build_identity
from labimus.training.checkpoint_acceptance import NAME


def register_verified_endpoints(server, identity):
    """Pin every ZMQ call, including automatic reconnection after server restart."""
    def check(expected_checkpoint_id):
        if expected_checkpoint_id != identity['checkpoint_id']:
            raise ValueError('Requested checkpoint does not match this server')

    def get_action(expected_checkpoint_id, observation, control_schema_id=None):
        check(expected_checkpoint_id)
        expected_schema = identity.get('robot_control_contract', {}).get(
            'schema_id', 'tianyi2_h2_absolute_joint_positions_v1')
        if (control_schema_id != expected_schema
                and not (control_schema_id is None and expected_schema == 'tianyi2_h2_absolute_joint_positions_v1')):
            raise ValueError('Requested control schema does not match this server')
        return server.policy.get_action(observation)

    def reset(expected_checkpoint_id):
        check(expected_checkpoint_id)
        return server.policy.reset()

    server.register_endpoint('labimus_get_action', get_action)
    server.register_endpoint('labimus_reset', reset)


def serve(args):
    run = args.run.expanduser().absolute()
    record = json.loads((run / NAME).read_text())
    checkpoint = args.checkpoint or run / record['model_path']
    identity = build_identity(run, checkpoint, args.policy)
    metadata = {'labimus_checkpoint': identity}
    if args.policy == 'pi05':
        from labimus.training.openpi_runtime import build_native_config
        from labimus.tools.openpi_tianyi2 import (_LEGACY_H3_ASSETS, _openpi_root,
                                                  configure_legacy_h3, validate_checkpoint)
        _openpi_root()
        from openpi.policies.policy_config import create_trained_policy
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer
        cfg = build_native_config(record['plan']['training_spec'])
        manifest = validate_checkpoint(checkpoint, cfg)
        if manifest.get('asset_id') in _LEGACY_H3_ASSETS:
            cfg = configure_legacy_h3(cfg, manifest)
            validate_checkpoint(checkpoint, cfg)
        policy = create_trained_policy(cfg, checkpoint)
        metadata.update(cfg.policy_metadata)
        metadata['inference_options'] = {'sampling': 'native_default'}
        print(json.dumps({'ready': True, 'port': args.port, **metadata}), flush=True)
        WebsocketPolicyServer(policy, host='127.0.0.1', port=args.port, metadata=metadata).serve_forever()
    elif args.policy == 'gr00t':
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from gr00t.policy.server_client import PolicyServer
        from labimus.training.gr00t_assets import checkpoint_for_inference
        metadata['inference_options'] = {'embodiment': 'NEW_EMBODIMENT', 'sampling': 'native_default'}
        with checkpoint_for_inference(checkpoint, getattr(args, 'backbone_path', None)) as (loading, assets):
            if assets is not None:
                metadata['inference_options']['backbone_assets'] = assets['backbone_identity']
                metadata['inference_options']['asset_relocation'] = loading != checkpoint.resolve()
            policy = Gr00tPolicy('NEW_EMBODIMENT', str(loading), device='cuda', strict=True)
            with PolicyServer(policy, host='127.0.0.1', port=args.port) as server:
                server.register_endpoint('labimus_metadata', lambda: metadata, requires_input=False)
                register_verified_endpoints(server, identity)
                print(json.dumps({'ready': True, 'port': args.port, **metadata}), flush=True)
                server.run()
    else:
        raise ValueError(f'Unsupported verified serving policy: {args.policy}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['pi05', 'gr00t'], required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Optional explicit path; must match the run record')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--image-crop', choices=['none', 'center95'], default='center95')
    parser.add_argument('--backbone-path', type=Path, help='Verified local GR00T Cosmos assets; creates only a temporary loading view')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be in 1..65535')
    serve(args)


if __name__ == '__main__':
    main()
