#!/usr/bin/env python3
"""Unified Labimus atomic evaluator entry point.

This launcher deliberately contains no model imports or task predicates. It maps
the model-agnostic CLI to the existing Arena driver, which owns scene construction,
SOP scoring, episode logging, and CSV generation.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from labimus.evaluation.artifacts import output_paths, reserve_outputs, validate_episode_outputs
from benchmark.core.paths import subprocess_environment


def validate_completed_outputs(command, num_episodes):
    mode = "workflow" if "--full_task" in command else "atomic"
    result = validate_episode_outputs(command, num_episodes, evaluation_mode=mode)
    if '--remote_checkpoint_id' in command:
        from labimus.policies.remote_identity import validate_result_identity
        validate_result_identity(result, command[command.index('--remote_checkpoint_id')+1])
    expected = {"evaluation_mode": mode}
    fields = ("policy", "scene_id", "seed") if mode == "workflow" else ("atomic_step", "policy", "scene_id", "seed")
    for key in fields:
        value = command[command.index("--" + key) + 1]
        expected[key] = int(value) if key == "seed" else value
    if result.get("num_episodes") != num_episodes:
        raise ValueError("Atomic result episode count differs from the request")
    if any(row.get(key) != value for row in result["episodes"] for key, value in expected.items()):
        raise ValueError("Atomic episode metadata differs from the requested step/policy/scene/seed")


def build_command(args: argparse.Namespace) -> list[str]:
    from benchmark.evaluation.base_mode import validate_base_mode
    base_mode = validate_base_mode(getattr(args, 'base_mode', 'floating'))
    policy = {"act": "act_labimus", "dp": "dp_labimus", "pi05": "pi0_remote_labimus", "gr00t": "gr00t_remote_labimus", "lingbot": "lingbot_remote_labimus", "fastwam": "fastwam_remote_labimus"}[args.policy]
    root = Path(__file__).resolve().parents[2]
    task_json = Path(args.task)
    if not task_json.is_absolute():
        task_json = root / task_json
    command = [
        sys.executable,
        str(root / "benchmark/scripts/eval_tianyi2.py"),
        "--headless",
        "--policy", policy,
        "--num_episodes", str(args.num_episodes),
        "--seed", str(args.seed),
        "--results_out", str(Path(args.results_out).resolve()),
        *(["--full_task"] if getattr(args, "full_task", False) else ["--atomic_step", args.atomic_step]),
        "tianyi2_data_collection",
        "--task", str(task_json),
        "--scene_id", args.scene_id,
        "--robot_init_position", *args.robot_init_position,
        "--robot_init_orientation", *args.robot_init_orientation,
    ]
    if getattr(args, "tianyi2_task_name", None):
        command[command.index("--task"):command.index("--task")] = [
            "--tianyi2_task_name", args.tianyi2_task_name]
    remote_prefix = {"pi05": "pi0", "gr00t": "gr00t", "lingbot": "lingbot", "fastwam": "fastwam"}.get(args.policy)
    if remote_prefix:
        if args.policy == "fastwam":
            if not getattr(args, "fastwam_task_id", None):
                raise ValueError("--fastwam_task_id is required for Fast-WAM")
            model_options = ["--fastwam_port", str(args.remote_port),
                             "--fastwam_task_id", args.fastwam_task_id]
        else:
            model_options = [f"--{remote_prefix}_host", args.remote_host,
                             f"--{remote_prefix}_port", str(args.remote_port)]
        if args.policy == "pi05":
            model_options += ["--pi0_variant", "pi05"]
    identity = getattr(args, 'remote_checkpoint_id', None)
    if identity is not None:
        from labimus.policies.remote_identity import validate_expected_id
        validate_expected_id(identity)
        if not remote_prefix:
            raise ValueError('remote_checkpoint_id is only supported for remote VLA policies')
        model_options += ['--remote_checkpoint_id', identity]
    if not remote_prefix:
        model_options = ["--model_path", str(Path(args.checkpoint).resolve())]
    marker = command.index("tianyi2_data_collection")
    command[marker:marker] = model_options
    if args.csv_out:
        command[command.index("--results_out") + 2:command.index("--results_out") + 2] = ["--csv_out", str(Path(args.csv_out).resolve())]
    options = ['--base_mode', base_mode, '--hand', getattr(args, 'hand', 'h2')]
    for key in ("episode_length_s", "initial_robot_state_json", "held_start_reference_json", "appearance_preset_json", "videos_out", "action_horizon", "policy_device", "decimation", "language_instruction"):
        value = getattr(args, key, None)
        if value is not None:
            if key in ("initial_robot_state_json", "held_start_reference_json", "appearance_preset_json", "videos_out"):
                value = Path(value).expanduser().resolve()
            options += [f"--{key}", str(value)]
    if getattr(args, "temporal_agg", None) is not None:
        options.append("--temporal_agg" if args.temporal_agg else "--no-temporal_agg")
    command[command.index("tianyi2_data_collection"):command.index("tianyi2_data_collection")] = options
    return command


def run_task_profile(*, selector: str) -> int:
    """Run one benchmark episode using the installed public assets."""
    parser = argparse.ArgumentParser(description=run_task_profile.__doc__)
    config_dir = ROOT / "benchmark/configs/atomic"
    workflows = json.loads((ROOT / "benchmark/configs/paper_cvpr2027/public_workflows.json").read_text())
    atomic = json.loads((config_dir / "paper_tasks.json").read_text())
    profiles = {"--task-profile": atomic | workflows, "--workflow-task": workflows}[selector]
    parser.add_argument(selector, dest="task_id", required=True, choices=profiles)
    parser.add_argument("--policy", required=True, choices=("act", "dp", "gr00t", "pi05", "lingbot", "fastwam"))
    parser.add_argument("--assets-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--remote_port")
    parser.add_argument("--remote_checkpoint_id")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    profile = profiles[args.task_id]
    public_workflow = args.task_id in workflows
    options = dict(profile["arguments"])
    catalog = args.assets_root.resolve() / "usds/scenes_of_model_evaluation" / options["task"]
    if not catalog.is_file():
        parser.error(f"Install the published assets: {catalog}")
    scenes = json.loads(catalog.read_text())
    scene = next((key for key, value in sorted(scenes.items())
                  if (catalog.parent / value).is_file()
                  and (catalog.parent / value).with_suffix(".json").is_file()), None)
    if scene is None:
        parser.error(f"No installed scene and layout pair in {catalog}")
    env = dict(os.environ, LABIMUS_ASSETS_ROOT=str(args.assets_root.resolve()))
    options["task"] = str(catalog)
    options.update(policy=args.policy, action_horizon=profile["execution_horizons"][args.policy], num_episodes=1)
    if args.policy in ("act", "dp"):
        if not args.checkpoint:
            parser.error("--checkpoint is required for ACT/DP")
        options["checkpoint"] = args.checkpoint
    else:
        if not args.remote_checkpoint_id:
            parser.error("--remote_checkpoint_id is required for remote policies")
        options["remote_checkpoint_id"] = args.remote_checkpoint_id
        if args.remote_port:
            options["remote_port"] = args.remote_port
        if args.policy == "fastwam":
            options["fastwam_task_id"] = args.task_id
    command = [sys.executable, "-m", "benchmark.scripts.eval_atomic"]
    for name, value in options.items():
        command.append("--" + name)
        if value is not True:
            command.extend(map(str, value if isinstance(value, list) else [value]))
    if args.policy == "act":
        command.append("--no-temporal_agg")
    if args.dry_run:
        command.append("--dry_run")
    if public_workflow:
        from tempfile import TemporaryDirectory

        extras = dict(profile["arguments"])
        del extras["task"]
        extras.update(scene_id=scene, results_out=str(args.output_dir.resolve() / "results.json"))
        extras["paper_procedure"] = {"101long": "01", "106long": "06", "108long": "08"}[args.task_id]
        if args.remote_port:
            extras["remote_port"] = int(args.remote_port)
        if args.remote_checkpoint_id:
            extras["remote_checkpoint_id"] = args.remote_checkpoint_id
        if args.policy == "fastwam":
            extras["fastwam_task_id"] = args.task_id
        if extras.get("initial_robot_state_json"):
            extras["initial_robot_state_json"] = str(ROOT / extras["initial_robot_state_json"])
        config = dict(
            policy=args.policy, task=str(catalog), checkpoint=args.checkpoint,
            execution_horizon=options["action_horizon"], seeds=[42],
            language_mode="va" if args.policy in ("act", "dp") else "global_workflow",
            extras=extras,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "workflow.json"
            path.write_text(json.dumps(config))
            workflow = [sys.executable, "-m", "benchmark.scripts.eval_workflow", "--config", str(path)]
            if args.dry_run:
                workflow.append("--dry_run")
            return subprocess.run(workflow, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, check=False).returncode

    result = args.output_dir.resolve() / "results.json"
    command.extend(["--seed", "42", "--scene_id", scene, "--results_out", str(result)])
    return subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, check=False).returncode


def main() -> int:
    for selector in ("--task-profile", "--workflow-task"):
        if selector in sys.argv[1:]:
            return run_task_profile(selector=selector)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    config_args, _ = pre.parse_known_args()
    defaults = {}
    if config_args.config:
        root = str(Path(__file__).resolve().parents[2])
        sys.path.insert(0, root)
        from labimus.interfaces.config import LabimusConfig
        cfg = LabimusConfig.load(config_args.config)
        if len(cfg.seeds) != 1:
            raise ValueError("One seed per process is supported; launch separate runs for multiple seeds")
        if cfg.language_mode not in ("va", "oracle_atomic"):
            raise ValueError("ACT/DP launchers require language_mode=va")
        ratio = 120 / cfg.control_frequency_hz
        if ratio < 1 or not ratio.is_integer():
            raise ValueError("control_frequency_hz must divide the 120 Hz physics frequency")
        defaults = dict(policy=cfg.policy, task=cfg.task, checkpoint=cfg.checkpoint,
                        num_episodes=cfg.num_episodes, seed=cfg.seeds[0],
                        action_horizon=cfg.execution_horizon, decimation=int(ratio), **cfg.extras)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--policy", choices=("act", "dp", "pi05", "gr00t", "lingbot", "fastwam"))
    parser.add_argument("--task", help="Collection task JSON path")
    parser.add_argument("--scene_id")
    parser.add_argument("--tianyi2_task_name", help="Registered evaluation task identity when the scene JSON stem differs.")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--atomic_step", help="SOP step name for standalone evaluation")
    scoring.add_argument("--full_task", action="store_true", help="Score the full task with a fixed instruction")
    parser.add_argument("--checkpoint")
    parser.add_argument("--hand", choices=("h2", "h3"), default="h2")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results_out")
    parser.add_argument("--csv_out", default=None)
    parser.add_argument("--episode_length_s", type=float)
    parser.add_argument("--base_mode", choices=("fixed", "floating"), default="floating",
                        help="Root constraint for this evaluation; static task templates select fixed.")
    parser.add_argument("--language_instruction", help="Explicit instruction sent to the policy")
    parser.add_argument("--initial_robot_state_json")
    parser.add_argument("--held_start_reference_json")
    parser.add_argument("--appearance_preset_json",
                        help="Optional frozen visual preset JSON for a pinned evaluation contract.")
    parser.add_argument("--videos_out")
    parser.add_argument("--action_horizon", type=int)
    parser.add_argument("--decimation", type=int, default=4)
    parser.add_argument("--temporal_agg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--policy_device", default="cuda")
    parser.add_argument("--remote_host", default="127.0.0.1")
    parser.add_argument("--remote_checkpoint_id")
    parser.add_argument("--fastwam_task_id")
    parser.add_argument("--remote_port", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Print command without launching Isaac Sim")
    parser.add_argument("--robot_init_position", nargs=3, default=("1.446", "1.114", "0"))
    parser.add_argument("--robot_init_orientation", nargs=3, default=("0", "0", "0"))
    known = {action.dest for action in parser._actions}
    if set(defaults) - known:
        parser.error(f"Unknown config extras: {sorted(set(defaults) - known)}")
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    if config_args.config:
        # These fields used to be accepted and then silently discarded.
        # Current chunk consumers infer their request cadence from execution_horizon.
        if cfg.inference_frequency_hz is not None:
            raise ValueError('Unsupported scheduling contract: explicit inference_frequency_hz is not implemented')
        if cfg.prediction_horizon is not None:
            if args.policy not in ('pi05', 'lingbot') or cfg.prediction_horizon != 50:
                raise ValueError('Unsupported scheduling contract for prediction_horizon')
    if args.remote_port is None:
        args.remote_port = 18200 if args.policy == "lingbot" else (19060 if args.policy == "fastwam" else (5555 if args.policy == "gr00t" else 8000))
    required = ("policy", "task", "scene_id", "results_out")
    if not (args.atomic_step or args.full_task):
        parser.error("Select --atomic_step or --full_task")
    for field in required:
        if not getattr(args, field):
            parser.error(f"--{field} is required via CLI or config")
    if args.policy in ("act", "dp") and not args.checkpoint:
        parser.error("--checkpoint is required for ACT/DP")
    if args.policy in ("pi05", "gr00t", "lingbot") and not (1 <= args.remote_port <= 65535):
        parser.error("--remote_port must be between 1 and 65535")
    if args.policy in ('pi05', 'lingbot'):
        if not args.language_instruction or not args.language_instruction.strip():
            parser.error(f'{args.policy} atomic evaluation requires --language_instruction')
        execution_horizon = 8 if args.policy == 'lingbot' else 50
        allowed_horizons = (None, execution_horizon)
        if args.policy == 'lingbot' and not config_args.config:
            # Older CLI commands passed the prediction horizon in this field.
            allowed_horizons += (50,)
        if args.action_horizon not in allowed_horizons or args.decimation != 4:
            parser.error(f'The TianYi2 {args.policy} contract requires action_horizon={execution_horizon} and decimation=4 (30 Hz)')
        args.action_horizon = execution_horizon
    if args.policy not in ("act", "dp", "pi05", "gr00t", "lingbot", "fastwam") or args.decimation < 1:
        parser.error("unsupported policy or nonpositive decimation")
    if args.num_episodes < 1 or (args.action_horizon is not None and args.action_horizon < 1):
        parser.error("episode count and action horizon must be positive")
    command = build_command(args)
    if args.dry_run:
        import shlex
        print(shlex.join(command))
        return 0
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else None
    if args.policy in ("act", "dp") and (not checkpoint.is_dir() or not (checkpoint / "config.json").is_file()):
        parser.error(f"Checkpoint must be a pretrained model directory containing config.json: {checkpoint}")
    task = Path(args.task)
    if not task.is_absolute():
        task = Path(__file__).resolve().parents[2] / task
    if not task.is_file():
        parser.error(f"Task JSON does not exist: {task}")
    reservation = ExitStack()
    try:
        reserved_fds = reservation.enter_context(reserve_outputs(command))
        result_path = output_paths(command)[0]
        record_path = result_path.with_name(result_path.name + ".launch.json")
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(mode="workflow" if args.full_task else "atomic", config=vars(args), argv=command,
                      started_at_utc=datetime.now(timezone.utc).isoformat(), status="starting")
        with record_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, indent=2) + "\n")
    except (ValueError, OSError) as exc:
        reservation.close()
        parser.error(str(exc))
    root = str(Path(__file__).resolve().parents[2])
    env = subprocess_environment(root, os.environ)
    try:
        code = subprocess.call(command, cwd=root, env=env, pass_fds=reserved_fds)
        record.update(status="finished" if code == 0 else "failed", backend_exit_code=code)
        if code == 0:
            try:
                validate_completed_outputs(command, args.num_episodes)
                record["output_verification"] = "passed"
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
                code = 1
                record.update(status="output_verification_failed", output_verification="failed",
                              error_type=type(exc).__name__, error=str(exc))
                print(f"Atomic output verification failed: {exc}", file=sys.stderr)
        record["exit_code"] = code
        return code
    except BaseException as exc:
        record.update(status="launch_failed", error_type=type(exc).__name__)
        raise
    finally:
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        finally:
            reservation.close()


if __name__ == "__main__":
    raise SystemExit(main())
