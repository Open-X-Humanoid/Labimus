# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""TianYi2 benchmark evaluation driver (config-driven, task-agnostic).

The slim, policy-inference sibling of ``tianyi2_zmq_collect.py``: build the same
collection env, then wire eval-specific bits from the per-task spec in
``benchmark.evaluation.eval_tasks`` -- swap in the SOP-driven success task --
run the upstream ``rollout_policy`` loop with a chosen policy, and write a
results JSON.

All eval wiring is data (``EVAL_TASKS``), not code: adding a task is one spec
entry. The collection env and all upstream framework code stay unmodified.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym

from isaaclab.app import AppLauncher

from benchmark.envs.tianyi2.data_collection_env import (
    Tianyi2DataCollectionEnvironment,
    Tianyi2Revo3DataCollectionEnvironment,
)
from benchmark.evaluation.eval_tasks import get_eval_task_spec
from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


def _add_benchmark_environment_cli_args(parser) -> None:
    subparsers = parser.add_subparsers(dest="example_environment", required=True, help="Benchmark environment to run")
    subparser = subparsers.add_parser(Tianyi2DataCollectionEnvironment.name)
    Tianyi2DataCollectionEnvironment.add_cli_args(subparser)


parser = get_isaaclab_arena_cli_parser()
parser.add_argument("--sop_bundle", help="Validated SOP task bundle directory")
parser.add_argument("--sop_validate_only", action="store_true", help="Build scene and audit bundle bindings without running a policy")
parser.add_argument(
    "--policy", type=str, default="zero_action",
    choices=["zero_action", "replay_hdf5", "pi0_remote", "act", "dp", "pi0_remote_labimus", "act_labimus", "dp_labimus", "gr00t_remote_labimus", "lingbot_remote_labimus", "fastwam_remote_labimus"],
)
parser.add_argument("--replay_hdf5", type=str, default=None, help="Collected demo to play back when --policy replay_hdf5.")
parser.add_argument("--replay_sample_rate_hz", type=float, default=None,
                    help="Verified source rate for replay streams without timestamps; never inferred from control frequency.")
parser.add_argument("--num_episodes", type=int, default=1)
parser.add_argument("--atomic_step", default=None, help="Score the first SOP step as a standalone atomic task")
parser.add_argument("--full_task", action="store_true", help="Score the full SOP with a fixed instruction")
parser.add_argument("--paper_procedure", choices=("01", "06", "08"))
parser.add_argument("--workflow_language_mode", choices=["va", "global_workflow"], default=None)
parser.add_argument("--decimation", type=int, default=4, help="physics steps per policy step (30Hz control at 120Hz sim).")
parser.add_argument("--episode_length_s", type=float, default=None, help="Override the task spec's episode length.")
parser.add_argument("--base_mode", choices=("fixed", "floating"), default="floating",
                    help="Evaluation root constraint, applied before simulator construction.")
parser.add_argument("--appearance_preset_json", type=str, default=None,
                    help="Optional content-pinned fixed visual preset (currently the historical 101-A seed-42 preset).")
parser.add_argument("--language_instruction", type=str, default=None, help="Override the task spec's instruction.")
parser.add_argument("--results_out", type=str, default="/tmp/eval_tianyi2_results.json")
parser.add_argument(
    "--episodes_out",
    type=str,
    default=None,
    help="JSONL of per-episode rows (default: alongside --results_out). These carry e_i "
    "and the success flag, which P_cond and the error statistics cannot be recovered "
    "from run-level means.",
)
parser.add_argument("--csv_out", type=str, default=None,
                    help="Optional flat CSV path for episode-level results.")
parser.add_argument("--baseline", type=str, default=None, help="Baseline label for the result rows (default: --policy).")
parser.add_argument(
    "--conditions",
    type=str,
    nargs="*",
    default=[],
    choices=["C", "D"],
    help="Perturbation conditions (paper Sec. 4.3): C=lighting, D=surface textures. "
    "Omit for the Standard condition.",
)
# pi0 remote policy passthrough (only used when --policy pi0_remote)
parser.add_argument("--pi0_host", type=str, default="127.0.0.1")
parser.add_argument("--pi0_port", type=int, default=8000)
parser.add_argument("--pi0_variant", type=str, default="pi05", choices=["pi0", "pi05"])
parser.add_argument("--gr00t_host", type=str, default="127.0.0.1")
parser.add_argument("--gr00t_port", type=int, default=5555)
parser.add_argument("--lingbot_host", type=str, default="127.0.0.1")
parser.add_argument("--lingbot_port", type=int, default=18200)
parser.add_argument("--fastwam_port", type=int, default=19060)
parser.add_argument("--fastwam_task_id", type=str, default=None)
parser.add_argument("--hand", type=str, default="h2", choices=["h2", "h3"],
                    help="h2 is the 26-D hand. h3 is the 56-D hand used by task 109.")
parser.add_argument("--remote_checkpoint_id", help="Expected verified checkpoint SHA256 identity")
# ACT/DP passthrough (only used when --policy act|dp; both share a constructor
# shape, unlike pi0's host/port, so these are unprefixed)
parser.add_argument("--model_path", type=str, default=None, help="Checkpoint dir for --policy act|dp.")
parser.add_argument("--policy_device", type=str, default="cuda")
parser.add_argument("--initial_robot_state_json", type=str, default=None,
                    help="JSON mapping of robot joint names to initial positions in radians.")
parser.add_argument("--held_start_reference_json", type=str, default=None,
                    help="Pinned 106-B/D H3 robot and held-pipette boundary state to restore each episode.")
parser.add_argument("--videos_out", type=str, default=None,
                    help="Record camera observations as MP4 files in this directory.")
parser.add_argument(
    "--camera_names", type=str, nargs="+", default=None,
    help="Arena camera_obs short names, positionally aligned with the checkpoint's "
    "own image features. Default: the checkpoint's own short names.",
)
parser.add_argument(
    "--temporal_agg", action=argparse.BooleanOptionalAction, default=None,
    help="Override checkpoint execution. ACT defaults to its saved n_action_steps "
    "when temporal_ensemble_coeff is null. DP defaults to chunk replay.",
)
parser.add_argument(
    "--action_horizon", type=int, default=None,
    help="Chunk-replay re-query interval. Unset uses the policy's own default.",
)
_add_benchmark_environment_cli_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
if args_cli.sop_validate_only and not args_cli.sop_bundle:
    parser.error("--sop_validate_only requires --sop_bundle")
if args_cli.sop_bundle:
    from benchmark.sop_pipeline.runtime import apply_bundle_arguments
    apply_bundle_arguments(args_cli)
remote_policies = ('pi0_remote_labimus', 'gr00t_remote_labimus', 'lingbot_remote_labimus', 'fastwam_remote_labimus')
if args_cli.policy in remote_policies and (args_cli.atomic_step is None or args_cli.remote_checkpoint_id is not None):
    from labimus.policies.remote_identity import validate_expected_id
    validate_expected_id(args_cli.remote_checkpoint_id)
elif args_cli.remote_checkpoint_id is not None:
    parser.error('remote_checkpoint_id requires a Labimus remote VLA policy')

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app


def _resolve_task_name(args) -> str:
    """Key into ``EVAL_TASKS`` for either scene mode.

    Scene-spec mode names the task directly. Layout mode passes a collection task
    JSON instead, whose stem is the task identity (e.g.
    ``101-electronic_balance_tare_task``) -- that stem is the eval spec's key, so a
    task is registered once and reachable from whichever mode the scene uses.
    """
    if getattr(args, "_sop_bundle_manifest", None):
        return args._sop_bundle_manifest['source']['evaluation_task']
    from benchmark.scenes.task_catalog import is_collection_task_json

    name = args.tianyi2_task_name or args.benchmark_task_name
    if name:
        return name
    if is_collection_task_json(getattr(args, "task", None)):
        if not getattr(args, "scene_id", None):
            raise ValueError(
                "Layout mode requires --scene_id (e.g. b101000); "
                "run benchmark/scripts/list_scene_ids.sh to list them."
            )
        return Path(args.task).stem
    raise ValueError(
        "eval_tianyi2 needs either --tianyi2_task_name <name> (scene-spec mode) "
        "or --task <collection task json> --scene_id <id> (layout mode)."
    )


def _build_success_task(
    arena_env, spec, episode_length_s, language_instruction, log_path="", context=None
):
    """Build the eval task from the spec's SOP protocol.

    Success is the protocol's final step; every step is scored, so SP / SP^(k)
    come from the same tracker that decides success. The precision probe (e_i) and
    the per-episode log ride along on the same tracker for the same reason.
    """
    from benchmark.evaluation.sop.check_methods import build_predicates
    from benchmark.evaluation.sop.precision import build_precision_probe
    from benchmark.evaluation.sop.protocol_loader import load_protocol_spec
    from benchmark.evaluation.sop.sop_task import Tianyi2SopTask

    if spec.sop_success is None:
        raise NotImplementedError(
            f"task {spec.scene_spec_name!r} declares no sop_success; "
            "every eval task is defined by an SOP protocol."
        )
    succ = spec.sop_success
    protocol = getattr(args_cli, "_sop_bundle_protocol", None)
    if protocol is None:
        protocol = load_protocol_spec(succ.protocol_name)
    if args_cli.paper_procedure:
        expected = {"01": "electronic_balance_tare", "06": "pipette_liquid_transfer_task",
                    "08": "pass_flask_with_both_hands"}[args_cli.paper_procedure]
        if args_cli.atomic_step or protocol.task_name != expected or episode_length_s != 60:
            raise ValueError("Paper procedure requires the matching complete SOP and a 60-second limit")
        if args_cli.paper_procedure == "06":
            # Frozen TOP15 long-run protocol. Keep independent aspiration unchanged.
            step = next(step for step in protocol.steps if step.name == "press_button_aspirate")
            step.rebound_distance = 0.0001
    if args_cli.atomic_step:
        from labimus.evaluation.atomic import select_atomic_protocol
        if args_cli.atomic_step == "press_button_aspirate" and args_cli.held_start_reference_json:
            from benchmark.evaluation.held_aspiration import select_held_b_protocol

            protocol = select_held_b_protocol(protocol, args_cli.atomic_step, args_cli.held_start_reference_json)
        elif args_cli.atomic_step == "place_pipette_back" and args_cli.held_start_reference_json:
            from benchmark.evaluation.pipette_return.held_eval_reset import select_held_d_protocol
            from benchmark.evaluation.pipette_return.strict_eval_d import build_predicates_d

            protocol = select_held_d_protocol(protocol, args_cli.atomic_step, args_cli.held_start_reference_json)
            build_predicates = build_predicates_d
        else:
            protocol = select_atomic_protocol(protocol, args_cli.atomic_step, boundary_restored=bool(args_cli.held_start_reference_json))
    probe = build_precision_probe(protocol, succ.bindings)
    if probe is None:
        print("[eval_tianyi2] protocol declares no precision step; P/P_cond unavailable", flush=True)
    else:
        print(
            f"[eval_tianyi2] precision: step={probe.step_name} tau={probe.threshold}{probe.unit}",
            flush=True,
        )
    return Tianyi2SopTask(
        spec=protocol,
        predicates=build_predicates(protocol, succ.bindings),
        episode_length_s=episode_length_s,
        task_description=language_instruction,
        success_step=args_cli.atomic_step or succ.success_step,
        precision_probe=probe,
        episode_log_path=log_path,
        episode_log_context=context,
        reset_joint_positions=spec.reset_joint_positions,
        settle_seconds=spec.settle_seconds,
        runtime_behavior_task=spec.runtime_behavior_task,
    )


def _attach_conditions(env_cfg, spec, args) -> bool:
    """Register the perturbation randomizer so each episode gets a fresh draw.

    Attached before the env is built rather than applied afterwards: Isaac Lab
    auto-resets inside ``env.step``, so a one-shot call at startup would leave every
    episode of a run sharing a single draw. Raises if a condition would be a no-op.
    """
    from benchmark.evaluation.conditions import attach_condition_randomizer

    conditions = [c.upper() for c in (args.conditions or [])]
    if not conditions:
        print("[eval_tianyi2] condition=Standard (no perturbation)", flush=True)
        return False
    attach_condition_randomizer(
        env_cfg, conditions, spec.randomization, seed=int(getattr(args, "seed", 0) or 0)
    )
    print(f"[eval_tianyi2] conditions={conditions} (re-sampled每 episode)", flush=True)
    return True


def _checked_remote_policy(inner, family, args, episode_context):
    expected = getattr(args, 'remote_checkpoint_id', None)
    if expected is not None:
        from labimus.policies.remote_identity import verify_policy_identity
        identity = verify_policy_identity(inner, family, expected)
    else:
        identity = {'verified': False, 'reason': 'legacy atomic run without expected identity'}
    if episode_context is not None:
        episode_context.update(remote_identity=identity, remote_checkpoint_id=expected,
                               remote_identity_verified=identity['verified'])
    return inner


def _make_policy(args, env, episode_context=None):
    from labimus.evaluation.policy_image_color import policy_image_color
    if args.policy == "lingbot_remote_labimus":
        if not args.remote_checkpoint_id:
            raise ValueError("LingBot requires --remote_checkpoint_id")
        from labimus.adapters.arena_action_adapter import ArenaActionAdapter
        from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
        from labimus.bridge.labimus_arena_policy import LabimusArenaPolicy
        from labimus.policies.factory import create_policy
        model_key = "lingbot" if args.hand == "h2" else "lingbot_h3"
        inner = create_policy(model_key, remote_host=args.lingbot_host,
                              remote_port=args.lingbot_port, seed=int(getattr(args, "seed", 0)),
                              expected_id=args.remote_checkpoint_id, task=_resolve_task_name(args))
        inner = _checked_remote_policy(inner, 'lingbot', args, episode_context)
        from labimus.evaluation.policy_image_color import policy_image_color
        image_color = policy_image_color(_resolve_task_name(args))
        return LabimusArenaPolicy(inner, ArenaObservationAdapter(args.hand, image_color=image_color),
                                  ArenaActionAdapter(args.hand), _resolve_task_name(args), episode_context)
    if args.policy == "fastwam_remote_labimus":
        if not args.remote_checkpoint_id or not args.fastwam_task_id:
            raise ValueError("Fast-WAM requires --remote_checkpoint_id and --fastwam_task_id")
        from benchmark.configs.tianyi2_hands import hand_spec
        from labimus.adapters.arena_action_adapter import ArenaActionAdapter
        from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
        from labimus.bridge.labimus_arena_policy import LabimusArenaPolicy
        from labimus.policies.factory import create_policy
        inner = create_policy("fastwam", task=args.fastwam_task_id,
                              checkpoint_sha256=args.remote_checkpoint_id,
                              joint_names=hand_spec(args.hand)["joint_names"],
                              seed=int(getattr(args, "seed", 0)), port=args.fastwam_port)
        if episode_context is not None:
            episode_context.update(remote_checkpoint_id=args.remote_checkpoint_id,
                                   remote_identity_verified=True,
                                   remote_identity={"verified": True, "family": "fastwam",
                                                    "checkpoint_sha256": args.remote_checkpoint_id,
                                                    "task": args.fastwam_task_id,
                                                    "contract": inner.metadata})
        # Fast-WAM receives raw RGB and applies its task-pinned training color internally.
        return LabimusArenaPolicy(inner, ArenaObservationAdapter(args.hand), ArenaActionAdapter(args.hand),
                                  _resolve_task_name(args), episode_context)
    if args.policy == "gr00t_remote_labimus":
        from labimus.adapters.arena_action_adapter import ArenaActionAdapter
        from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
        from labimus.bridge.labimus_arena_policy import LabimusArenaPolicy
        from labimus.policies.gr00t_labimus_policy import Gr00tLabimusPolicy
        inner = Gr00tLabimusPolicy(args.gr00t_host, args.gr00t_port,
                                  action_horizon=args.action_horizon if args.action_horizon is not None else 16,
                                  hand=args.hand)
        return LabimusArenaPolicy(_checked_remote_policy(inner, 'gr00t', args, episode_context),
                                  ArenaObservationAdapter(
                                      args.hand, image_color=policy_image_color(_resolve_task_name(args))),
                                  ArenaActionAdapter(args.hand), _resolve_task_name(args), episode_context)
    if args.policy == "pi0_remote_labimus":
        # Routes through the Labimus v1 foundation layer (Spec-01):
        # ArenaObservationAdapter -> Pi0LabimusPolicy -> ArenaActionAdapter, bridged
        # by LabimusArenaPolicy. Everything else in this file (SOP task, conditions,
        # episode logging, CLI) is unchanged -- only this branch is new.
        from labimus.adapters.arena_action_adapter import ArenaActionAdapter
        from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
        from labimus.bridge.labimus_arena_policy import LabimusArenaPolicy
        from labimus.policies.pi0_labimus_policy import Pi0LabimusPolicy

        inner = Pi0LabimusPolicy(
            remote_host=args.pi0_host, remote_port=args.pi0_port, policy_variant=args.pi0_variant,
            ping_timeout=120.0, hand=args.hand,
        )
        inner = _checked_remote_policy(inner, 'pi05', args, episode_context)
        return LabimusArenaPolicy(
            inner_policy=inner,
            obs_adapter=ArenaObservationAdapter(args.hand,
                image_color=policy_image_color(_resolve_task_name(args))),
            action_adapter=ArenaActionAdapter(args.hand),
            task_id=_resolve_task_name(args),
            latency_sink=episode_context,
        )
    if args.policy in ("act_labimus", "dp_labimus"):
        # Same Labimus-schema routing as pi0_remote_labimus (Spec-01), for the
        # ACT/DP checkpoints added in Spec-02: ArenaObservationAdapter ->
        # Act/DpLabimusPolicy -> ArenaActionAdapter, bridged by LabimusArenaPolicy.
        if not args.model_path:
            raise ValueError(f"--model_path is required for --policy {args.policy}")
        from labimus.adapters.arena_action_adapter import ArenaActionAdapter
        from labimus.adapters.arena_observation_adapter import ArenaObservationAdapter
        from labimus.bridge.labimus_arena_policy import LabimusArenaPolicy

        from benchmark.configs.tianyi2_hands import hand_for_action_dim
        from labimus.policies.factory import create_policy
        inner = create_policy(
            "act" if args.policy == "act_labimus" else "dp",
            model_path=args.model_path,
            device=args.policy_device,
            temporal_agg=args.temporal_agg,
            action_horizon=args.action_horizon,
        )
        if hand_for_action_dim(inner.action_dim) != args.hand:
            raise ValueError(f"checkpoint action dim {inner.action_dim} does not match --hand {args.hand}")
        return LabimusArenaPolicy(
            inner_policy=inner,
            obs_adapter=ArenaObservationAdapter(
                args.hand, image_color=policy_image_color(_resolve_task_name(args))),
            action_adapter=ArenaActionAdapter(args.hand),
            task_id=_resolve_task_name(args),
            latency_sink=episode_context,
        )
    if args.policy == "pi0_remote":
        from benchmark.policies.tianyi2_pi0_policy import Tianyi2Pi0RemotePolicy

        return Tianyi2Pi0RemotePolicy.from_dict(
            {"remote_host": args.pi0_host, "remote_port": args.pi0_port, "policy_variant": args.pi0_variant}
        )
    if args.policy == "replay_hdf5":
        if not args.replay_hdf5:
            raise ValueError("--replay_hdf5 is required for --policy replay_hdf5")
        from benchmark.policies.tianyi2_replay_policy import ReplayJointPolicy
        return ReplayJointPolicy(args.replay_hdf5, sample_rate_hz=args.replay_sample_rate_hz)
    if args.policy in ("act", "dp"):
        # Both wrap Tianyi2LerobotChunkPolicyBase and share an identical
        # constructor shape (unlike pi0's host/port), so one lookup + one
        # construction call covers both instead of duplicating the branch.
        if not args.model_path:
            raise ValueError(f"--model_path is required for --policy {args.policy}")
        if args.policy == "act":
            from benchmark.policies.tianyi2_act_policy import Tianyi2ActPolicy as PolicyCls
        else:
            from benchmark.policies.tianyi2_dp_policy import Tianyi2DpPolicy as PolicyCls
        policy = PolicyCls(
            model_path=args.model_path,
            device=args.policy_device,
            camera_names=args.camera_names,
            temporal_agg=args.temporal_agg,
            action_horizon=args.action_horizon,
        )
        from benchmark.configs.tianyi2_hands import hand_for_action_dim
        if hand_for_action_dim(policy.action_dim) != args.hand:
            raise ValueError(f"checkpoint action dim {policy.action_dim} does not match --hand {args.hand}")
        from benchmark.evaluation.policy_image_color import PolicyImageColor
        return PolicyImageColor(policy, policy_image_color(_resolve_task_name(args)))
    from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicy, ZeroActionPolicyCfg

    return ZeroActionPolicy(ZeroActionPolicyCfg())


def main() -> None:
    from benchmark.core.arena_env_builder import BenchmarkArenaEnvBuilder
    from isaaclab_arena.evaluation.policy_runner import rollout_policy

    task_name = _resolve_task_name(args_cli)
    from labimus.evaluation.policy_image_color import policy_image_color
    spec = getattr(args_cli, "_sop_bundle_spec", None) or get_eval_task_spec(task_name)
    bundle_manifest = getattr(args_cli, "_sop_bundle_manifest", None)
    evaluation_mode = bundle_manifest['mode'] if bundle_manifest else ("atomic" if args_cli.atomic_step else "workflow")
    bundle_hash = None
    if bundle_manifest:
        from benchmark.sop_pipeline.task_bundle import sha256
        bundle_hash = sha256(Path(args_cli.sop_bundle)/'manifest.json')
    episode_length_s = args_cli.episode_length_s if args_cli.episode_length_s is not None else spec.episode_length_s
    language_instruction = args_cli.language_instruction or spec.language_instruction
    from labimus.evaluation.protocol import default_workflow_language_mode
    workflow_language_mode = args_cli.workflow_language_mode or default_workflow_language_mode(args_cli.policy)
    if args_cli.workflow_language_mode and args_cli.atomic_step:
        raise ValueError('Workflow language mode cannot be combined with atomic_step')
    if evaluation_mode == 'workflow' and not args_cli.full_task and args_cli.policy.endswith('_labimus'):
        expected_mode = default_workflow_language_mode(args_cli.policy)
        if workflow_language_mode != expected_mode:
            raise ValueError('Workflow language mode does not match policy family')

    condition = "+".join(c.upper() for c in args_cli.conditions) if args_cli.conditions else "standard"
    baseline = args_cli.baseline or args_cli.policy
    episodes_out = args_cli.episodes_out or os.path.splitext(args_cli.results_out)[0] + "_episodes.jsonl"
    csv_out = args_cli.csv_out or os.path.splitext(episodes_out)[0] + ".csv"
    for output_path in (args_cli.results_out, episodes_out, csv_out):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    # Fresh file per run: the recorder appends, so a re-run into the same path would
    # otherwise silently double-count every episode in the aggregate.
    if os.path.exists(episodes_out):
        os.remove(episodes_out)
    episode_context = {
        "task": task_name,
        "condition": condition,
        "baseline": baseline,
        "seed": getattr(args_cli, "seed", None),
        "scene_id": getattr(args_cli, "scene_id", None),
        "evaluation_mode": evaluation_mode,
        "sop_bundle_hash": bundle_hash,
        "sop_protocol_name": spec.sop_success.protocol_name,
        "paper_procedure": args_cli.paper_procedure,
        "sop_settle_seconds": spec.settle_seconds,
        "language_mode": None if args_cli.atomic_step else workflow_language_mode,
        "language_instruction": language_instruction,
        "atomic_step": args_cli.atomic_step,
        "policy": args_cli.policy,
        "policy_image_color": policy_image_color(task_name),
        "action_mode": "joint_position",
        "control_frequency_hz": 120.0 / args_cli.decimation,
    }
    checkpoint_path = getattr(args_cli, "model_path", None)
    if checkpoint_path:
        checkpoint_root = Path(checkpoint_path).expanduser()
        if (checkpoint_root / "config.json").is_file() and (checkpoint_root / "model.safetensors").is_file():
            from labimus.evaluation.artifacts import checkpoint_identity
            episode_context["checkpoint_identity"] = checkpoint_identity(checkpoint_root)
    remote_checkpoint_id = getattr(args_cli, "remote_checkpoint_id", None)
    if remote_checkpoint_id:
        episode_context["checkpoint_identity"] = {"remote_checkpoint_id": remote_checkpoint_id}

    # 0) particle tasks (102/103/104's [particles] table): collection reaches this
    # config through launcher.py, which eval never runs -- without this, the scene
    # builds with every prop except the particles, silently. Load the same
    # collection TOML collection itself resolves against (single source of truth)
    # and re-serialize into the same --particles_config_json shape
    # data_collection_env.py's env-cfg callback already knows how to consume, so
    # that callback needs no changes.
    if spec.particles_task_id is not None:
        from benchmark.collection.config_loader import load_task_config
        from benchmark.collection.scene_features.particles import particle_config_to_json

        particles_config = load_task_config(spec.particles_task_id).particles
        if particles_config is None:
            raise ValueError(
                f"task {task_name!r} sets particles_task_id={spec.particles_task_id!r}, "
                "but that collection task has no [particles] table"
            )
        args_cli.particles_config_json = particle_config_to_json(particles_config)
        print(
            f"[eval_tianyi2] particles: {particles_config.count} from "
            f"collection task {spec.particles_task_id!r} (anchor={particles_config.anchor_asset})",
            flush=True,
        )

    # The aspiration evaluator requires the native liquid recorder. Return scoring does not use it.
    args_cli.evaluation_pipette_liquid = task_name in (
        "106-pipette_liquid_transfer_task",
        "106_B-pipette_liquid_transfer_task",
    )
    if args_cli.atomic_step == "press_button_aspirate" and args_cli.held_start_reference_json:
        args_cli.collection_task_name = "pipette_liquid_transfer_task"

    # 1) build the scene (layout mode assembles assets with their real types)
    environment_cls = (
        Tianyi2Revo3DataCollectionEnvironment if args_cli.hand == "h3" else Tianyi2DataCollectionEnvironment
    )
    arena_env = environment_cls().get_env(args_cli)

    # 3) swap in the real eval success task
    arena_env.task = _build_success_task(
        arena_env, spec, episode_length_s, language_instruction, episodes_out, episode_context
    )

    # 4) build the registered env; eval override (policy control rate)
    arena_builder = BenchmarkArenaEnvBuilder(arena_env, args_cli)
    env_name, env_cfg, env_kwargs = arena_builder.build_registered()
    env_cfg.decimation = args_cli.decimation
    from benchmark.evaluation.eval_cameras import configure_eval_cameras
    configure_eval_cameras(env_cfg)
    from benchmark.evaluation.base_mode import configure_base_mode, verify_base_mode
    configure_base_mode(env_cfg, args_cli.base_mode)
    if args_cli.policy == "replay_hdf5" and not args_cli.initial_robot_state_json:
        import json as _json
        from benchmark.policies.tianyi2_replay_policy import initial_joint_positions
        replay_init = Path(args_cli.results_out).with_suffix(".replay_init.json")
        replay_init.write_text(_json.dumps(initial_joint_positions(args_cli.replay_hdf5)))
        args_cli.initial_robot_state_json = str(replay_init)
    held_start_data = None
    held_start_sha256 = None
    initial_joints = None
    if args_cli.held_start_reference_json:
        if args_cli.atomic_step not in ("press_button_aspirate", "place_pipette_back"):
            raise ValueError("held_start_reference_json is only valid for the 106-B or 106-D atomic step")
        from labimus.evaluation.held_start import (
            clamp_joint_positions, load_held_start, robot_joint_positions, usd_joint_limits,
        )
        held_step = "B" if args_cli.atomic_step == "press_button_aspirate" else "D"
        held_start_data, held_start_sha256 = load_held_start(args_cli.held_start_reference_json, held_step)
        if not args_cli.initial_robot_state_json:
            initial_joints, held_start_joint_limit_adjustments = clamp_joint_positions(
                robot_joint_positions(held_start_data),
                usd_joint_limits(env_cfg.scene.robot.spawn.usd_path),
            )
        else:
            held_start_joint_limit_adjustments = []
        episode_context["held_start_joint_limit_adjustments"] = held_start_joint_limit_adjustments
    else:
        initial_joints = None
        held_start_joint_limit_adjustments = []
    if args_cli.initial_robot_state_json or held_start_data is not None:
        import math
        if initial_joints is None:
            with open(args_cli.initial_robot_state_json, encoding="utf-8") as f:
                initial_joints = json.load(f)
            if held_start_data is not None:
                from labimus.evaluation.held_start import clamp_joint_positions, usd_joint_limits
                initial_joints, initial_joint_limit_adjustments = clamp_joint_positions(
                    initial_joints, usd_joint_limits(env_cfg.scene.robot.spawn.usd_path)
                )
                episode_context["initial_joint_limit_adjustments"] = initial_joint_limit_adjustments
        init_state = env_cfg.scene.robot.init_state
        known_joints = dict(init_state.joint_pos)
        if not isinstance(initial_joints, dict) or not initial_joints:
            raise ValueError("initial_robot_state_json must be a nonempty joint-name mapping")
        for name, value in initial_joints.items():
            if name not in known_joints or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid initial robot joint: {name}={value!r}")
        known_joints.update(initial_joints)
        # H2 passive fingers must satisfy the USD mimic constraints at reset.
        from benchmark.evaluation.mimic_initial_state import complete_mimic_initial_positions
        known_joints = complete_mimic_initial_positions(
            env_cfg.scene.robot.spawn.usd_path, known_joints)
        init_state.joint_pos = known_joints
        env_cfg.scene.robot.init_state = init_state
    else:
        from benchmark.configs.tianyi2_robot import TIANYI2_ROBOT_CONFIG

        init_state = env_cfg.scene.robot.init_state
        joint_pos = dict(init_state.joint_pos)
        for side in ("l", "r"):
            for name, value in zip(
                TIANYI2_ROBOT_CONFIG[f"{side}_arm_joint_name"],
                TIANYI2_ROBOT_CONFIG[f"{side}_arm_home_pose"],
                strict=True,
            ):
                joint_pos[name] = float(value)
        init_state.joint_pos = joint_pos
        env_cfg.scene.robot.init_state = init_state
        print("[eval_tianyi2] arm start pose = collection home", flush=True)

    # 5) perturbation conditions (paper Sec. 4.3), registered before construction
    _attach_conditions(env_cfg, spec, args_cli)

    env = gym.make(env_name, cfg=env_cfg, **env_kwargs)
    env = env.unwrapped
    env._evaluation_task_name = task_name
    if held_start_data is not None:
        if args_cli.atomic_step == "press_button_aspirate":
            from benchmark.evaluation.held_aspiration import install_held_b_reset

            output = Path(args_cli.results_out).resolve().parent / "held_reset"
            install_held_b_reset(env, args_cli.held_start_reference_json, output, episode_context)
        elif args_cli.atomic_step == "place_pipette_back":
            from benchmark.evaluation.pipette_return.held_eval_reset import install_held_d_reset

            output = Path(args_cli.results_out).resolve().parent / "held_reset"
            install_held_d_reset(env, args_cli.held_start_reference_json, output, episode_context)
        else:
            from labimus.evaluation.held_start import restore_held_start_on_resets

            restore_held_start_on_resets(env, held_start_data)
        episode_context["held_start_reference_sha256"] = held_start_sha256
        episode_context["held_start_schema"] = held_start_data["schema"]
    if args_cli.appearance_preset_json:
        from benchmark.evaluation.fixed_appearance import (
            FixedAppearance, validate_fixed_appearance_preset,
        )
        if (task_name not in ("101-A-open_balance_door",
                              "101_A-open_door_of_3cm_random_balance_with_right_arm")
                or args_cli.atomic_step != "open_balance_door"
                or args_cli.scene_id != "b101086"
                or int(args_cli.seed or 0) != 42
                or args_cli.hand != "h2"):
            env.close()
            raise ValueError("The fixed appearance preset is pinned to 101-A, b101086, seed 42, H2")
        preset = validate_fixed_appearance_preset(
            args_cli.appearance_preset_json, Path(__file__).resolve().parents[2],
            scene_id=args_cli.scene_id, seed=42)
        visual = FixedAppearance(preset, Path(args_cli.results_out).parent / "appearance_applied.json")
        native_reset = env.reset

        def visual_reset(*reset_args, **reset_kwargs):
            return visual.apply(env, native_reset(*reset_args, **reset_kwargs))

        env.reset = visual_reset
    try:
        episode_context['base_mode'] = verify_base_mode(env, args_cli.base_mode)
    except BaseException:
        env.close()
        raise

    if bundle_manifest:
        from benchmark.sop_pipeline.runtime import validate_runtime_bindings
        errors = validate_runtime_bindings(env, spec.sop_success.bindings)
        if errors:
            env.close()
            raise ValueError("SOP live binding audit failed: " + "; ".join(errors))
        if args_cli.sop_validate_only:
            Path(args_cli.results_out).write_text(json.dumps({
                "sop_bundle_hash": bundle_hash, "scene_id": bundle_manifest['scene_id'],
                "runtime_bindings": "passed", "replay": "not_run",
                "episode_length_s": episode_length_s,
            }, indent=2))
            env.close()
            return

    # Config construction deep-copies dictionaries; bind runtime telemetry only
    # after the recorder instances have been constructed.
    from benchmark.evaluation.sop.episode_log import SopEpisodeLogRecorder
    for recorder in env.recorder_manager._terms.values():
        if isinstance(recorder, SopEpisodeLogRecorder):
            recorder.context = episode_context

    # 6) policy
    try:
        policy = _make_policy(args_cli, env, episode_context)
    except BaseException:
        env.close()
        raise
    # Collection applies these non-policy posture targets before every step.
    # The 26-D arm/hand action does not control the lower-body/head joints.
    from benchmark.evaluation.tianyi2_posture import Tianyi2PostureWrapper
    env = Tianyi2PostureWrapper(env)
    from benchmark.evaluation.simulation_health import SimulationHealthWrapper
    env = SimulationHealthWrapper(env)
    if args_cli.appearance_preset_json:
        from benchmark.evaluation.fixed_appearance import FixedAppearanceStepWrapper
        env = FixedAppearanceStepWrapper(env, visual)
    if args_cli.videos_out:
        from isaaclab_arena.video.camera_observation_video_recorder import CameraObsVideoRecorder

        class RgbCameraRecorder(CameraObsVideoRecorder):
            def _write_frame(self, camera_name, env_idx, frame):
                # Tianyi2 also exposes single-channel depth observations.
                if camera_name.endswith("_rgb"):
                    super()._write_frame(camera_name, env_idx, frame)

        env = RgbCameraRecorder(env, video_folder=args_cli.videos_out,
                                fps=round(1.0 / env.unwrapped.step_dt))

    # 7) run the upstream eval loop
    print(
        f"[eval_tianyi2] task={task_name} policy={args_cli.policy} "
        f"num_episodes={args_cli.num_episodes} seed={getattr(args_cli, 'seed', None)}",
        flush=True,
    )
    lifecycle_report = None
    if evaluation_mode == 'workflow' and not args_cli.full_task and args_cli.policy.endswith('_labimus'):
        from labimus.evaluation.workflow import run_workflow
        try:
            metrics, lifecycle_report = run_workflow(
                env, policy, args_cli.num_episodes, language_instruction,
                rollout=rollout_policy, context=episode_context, language_mode=workflow_language_mode)
        except BaseException:
            env.close()
            raise
    else:
        metrics = rollout_policy(env, policy, num_steps=None, num_episodes=args_cli.num_episodes)


    # 8) results (upstream save_metrics_to_file is unused; write our own schema)
    out: dict[str, Any] = {
        "task": task_name,
        "policy": args_cli.policy,
        "seed": getattr(args_cli, "seed", None),
        "num_episodes": args_cli.num_episodes,
        "episode_length_s": episode_length_s,
        "language_instruction": language_instruction,
        "condition": condition,
        "baseline": baseline,
        "scene_id": getattr(args_cli, "tianyi2_scene_id", None) or getattr(args_cli, "scene_id", None),
        "metrics": {},
        "episodes_path": episodes_out,
        "evaluation_mode": evaluation_mode,
        "sop_bundle_hash": bundle_hash,
        "workflow_lifecycle": lifecycle_report,
        "base_mode": episode_context['base_mode'],
        "remote_identity": episode_context.get('remote_identity'),
        "checkpoint_identity": episode_context.get('checkpoint_identity'),
        "policy_image_color": episode_context.get('policy_image_color'),
        "initial_robot_state_json": args_cli.initial_robot_state_json,
        "held_start_reference_json": args_cli.held_start_reference_json,
        "held_start_reference_sha256": held_start_sha256,
        "held_start_joint_limit_adjustments": held_start_joint_limit_adjustments,
        "videos_out": args_cli.videos_out,
        "action_mode": "joint_position",
        "camera_names": args_cli.camera_names or ["head"],
        "control_frequency_hz": 120.0 / args_cli.decimation,
        "inference_frequency_hz": episode_context.get("inference_frequency_hz"),
        "prediction_horizon": episode_context.get("prediction_horizon"),
        "execution_horizon": episode_context.get("execution_horizon"),
        "csv_path": csv_out,
    }
    if metrics is not None:
        try:
            for name, entry in metrics.metric_data_entries.items():
                out["metrics"][name] = float(entry.metric_value)
            out["num_episodes_run"] = int(metrics.num_episodes)
        except Exception as exc:  # noqa: BLE001
            out["metrics_error"] = repr(exc)
            out["metrics_repr"] = repr(metrics)

    # Inline the per-episode rows so one result file is self-contained; the JSONL
    # stays on disk as the crash-safe copy.
    if os.path.exists(episodes_out):
        from labimus.evaluation.results import finalize_episode_records
        out["episodes"] = finalize_episode_records(episodes_out, csv_out)
        print(f"[eval_tianyi2] {len(out['episodes'])} episode row(s) -> {episodes_out}", flush=True)

    if args_cli.paper_procedure:
        # Runtime SOP metrics can use different weights or completion gates.
        episodes = out.get("episodes", [])
        out["metrics"] = {}
        if episodes:
            out["metrics"] = {
                "S": sum(bool(row["success"]) for row in episodes) / len(episodes),
                "SP": sum(row["step_score"] for row in episodes) / len(episodes),
            }
        out.pop("metrics_repr", None)

    print("##### EVAL RESULT #####", flush=True)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    with open(args_cli.results_out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[eval_tianyi2] wrote {args_cli.results_out}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
