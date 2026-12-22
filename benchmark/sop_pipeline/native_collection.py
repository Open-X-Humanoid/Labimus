"""Compile and validate native collection plans from deployed task bundles."""
from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
import subprocess
import tomllib

from benchmark.sop_pipeline.deployed import load_deployed, option, sha, write


COLLECTION_CONFIGS = {
    "101-A": "101-electronic_balance_tare_task.toml",
    "101-D": "101-electronic_balance_tare_task.toml",
    "101-B": "101-electronic_balance_tare_task.toml",
    "101": "101-electronic_balance_tare_task.toml",
    "103-A": "103-install_funnel.toml",
    "106-A": "106-pipette_liquid_transfer_task.toml",
    "106-B": "106-pipette_liquid_transfer_task.toml",
    "106-D": "106-pipette_liquid_transfer_task.toml",
    "106": "106-pipette_liquid_transfer_task.toml",
    "108-A": "108-pass_flask_with_both_hands.toml",
    "108": "108-pass_flask_with_both_hands.toml",
    "109": "109-stirrer-activation.toml",
}
SUBTASKS = {
    "101-A": "A", "101-B": "B", "101-D": "D", "103-A": "A",
    "106-A": "A", "106-B": "B", "106-D": "D", "108-A": "A",
}
HELD = {
    "106-B": ("106_b_held_start.json", "held_pipette_b.py", "labimus_106_b_held_start_v1"),
    "106-D": ("106_d_held_start.json", "held_pipette_d.py", "labimus_106_d_held_start_v1"),
}
WORKFLOWS = {"101", "106", "108"}
RUNTIME_ROOT = Path(__file__).resolve().parents[2]


def _select_resource(manifest: dict, basename: str) -> Path:
    matches = {Path(path).resolve() for path in manifest["resources"] if Path(path).name == basename}
    if not matches:
        raise ValueError(f"deployed collection resource is missing: {basename}")
    roots = [Path(root).resolve() for root in manifest["job"].get("env", {}).get("PYTHONPATH", "").split(os.pathsep) if root]
    for root in roots:
        selected = [path for path in matches if path.is_relative_to(root)]
        if selected:
            if len(selected) != 1:
                raise ValueError(f"ambiguous collection resource within {root}: {basename}")
            return selected[0]
    if len(matches) == 1:
        return next(iter(matches))
    raise ValueError(f"collection resource {basename} is not attributable to PYTHONPATH precedence")


def compile_native_collection(bundle, sop_contract, out) -> dict:
    manifest = load_deployed(bundle)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    contract_path = Path(sop_contract) / "contract.json"
    contract = json.loads(contract_path.read_text())
    bundle_hash = sha(Path(bundle) / "manifest.json")
    if (contract.get("schema_version") != "native-sop-v1"
            or contract.get("task_id") != manifest["task_id"]
            or contract.get("bundle_manifest_sha256") != bundle_hash
            or not str(contract.get("status", "")).startswith("verified_")):
        raise ValueError("SOP contract does not match deployed bundle")

    task_id = manifest["task_id"]
    config = _select_resource(manifest, COLLECTION_CONFIGS[task_id])
    launcher = RUNTIME_ROOT / "benchmark/collection/launcher.py"
    collector = RUNTIME_ROOT / "benchmark/scripts/tianyi2_zmq_collect.py"
    held_runtime = RUNTIME_ROOT / "benchmark/collection/held_start_runtime.py"
    workflow_concat = RUNTIME_ROOT / "benchmark/sop_pipeline/workflow_concat.py"
    for runtime_file in (launcher, collector, held_runtime, workflow_concat):
        if not runtime_file.is_file():
            raise ValueError(f"collection runtime is missing: {runtime_file}")
    hand = option(manifest["job"]["argv"], "--hand")
    robot = {"h2": "tianyi2", "h3": "tianyi2_revo3"}.get(hand)
    if robot is None:
        raise ValueError(f"unsupported collection hand: {hand}")
    scene_id = manifest["job"].get("expected", {}).get("scene_id") or option(manifest["job"]["argv"], "--scene_id")
    python = manifest["job"]["argv"][0]
    base = [python, "-m", "benchmark.collection.launcher", "--robot", robot,
            "--task", str(config), "--scene_id", scene_id]
    validation_command = [*base, "--validate_only"]
    subtask = SUBTASKS.get(task_id)
    if task_id in WORKFLOWS:
        config_data = tomllib.loads(config.read_text())
        subtask_ids = config_data.get("task", {}).get("default_subtasks")
        if not isinstance(subtask_ids, list) or not subtask_ids or not all(isinstance(item, str) for item in subtask_ids):
            raise ValueError("workflow collection config is missing task.default_subtasks")
        segment_stage_mapping = {item: [item] for item in subtask_ids}
    elif subtask:
        subtask_ids = [subtask]
        segment_stage_mapping = None
    else:
        subtask_ids = ["A"]
        segment_stage_mapping = None
    collection_commands = [[*base, "--subtask_id", item] for item in subtask_ids]
    assembly_command = None
    if task_id in WORKFLOWS:
        assembly_command = [python, "-m", "benchmark.sop_pipeline.workflow_concat",
                            "--task-id", task_id, "--hand", hand]
        for item in subtask_ids:
            assembly_command += ["--stage", f"{item}={{{item}_HDF5}}"]
        assembly_command += ["--out", "{WORKFLOW_HDF5}", "--report", "{WORKFLOW_REPORT_JSON}"]

    held = None
    expected_held = manifest["job"].get("expected", {}).get("held_start_reference_sha256")
    if task_id in HELD:
        reference_name, module_name, schema = HELD[task_id]
        reference, module = _select_resource(manifest, reference_name), _select_resource(manifest, module_name)
        if sha(reference) != expected_held:
            raise ValueError("deployed held-start hash differs from native evaluation contract")
        data = json.loads(reference.read_text())
        if data.get("schema") != schema:
            raise ValueError("deployed held-start schema differs from native collection contract")
        held = {"path": str(reference), "sha256": sha(reference), "schema": schema,
                "module": str(module), "module_sha256": sha(module)}
        collection_commands[0] += ["--held_start_reference_json", str(reference),
                                   "--held_start_module", str(module)]
        validation_command = [*base, "--subtask_id", SUBTASKS[task_id],
                              "--held_start_reference_json", str(reference),
                              "--held_start_module", str(module), "--validate_only"]
    elif expected_held is not None:
        raise ValueError("unexpected held-start contract")

    plan = {
        "schema_version": "native-collection-v1",
        "task_id": task_id,
        "bundle_manifest_sha256": bundle_hash,
        "sop_contract_sha256": sha(contract_path),
        "robot": robot,
        "hand": hand,
        "scene_id": scene_id,
        "subtask_id": subtask,
        "subtask_ids": subtask_ids,
        "segment_stage_mapping": segment_stage_mapping,
        "accepted_trajectory_layouts": (
            {
                "complete": {"segments": ["ABC"], "evaluation_stages": ["A", "B", "C"]},
                "legacy_two_segment": {"segments": ["A", "B"],
                                       "segment_stage_mapping": {"A": ["A"], "B": ["B", "C"]}},
                "three_segment": {"segments": ["A", "B", "C"],
                                  "segment_stage_mapping": {"A": ["A"], "B": ["B"], "C": ["C"]}},
            } if task_id == "108" else None
        ),
        "collection_config": str(config),
        "collection_config_sha256": sha(config),
        "launcher": str(launcher),
        "launcher_sha256": sha(launcher),
        "held_start": held,
        "expected_held_start_sha256": expected_held,
        "validation_command": validation_command,
        "collection_command": collection_commands[0],
        "collection_commands": collection_commands,
        "assembly_command": assembly_command,
        "output_transport": "xrocs_zmq",
        "runtime_resources": {str(path): sha(path) for path in (launcher, collector, held_runtime, workflow_concat)},
        "environment": {
            **manifest["job"].get("env", {}),
            "PYTHONPATH": os.pathsep.join([
                str(RUNTIME_ROOT), manifest["job"].get("env", {}).get("PYTHONPATH", "")
            ]).rstrip(os.pathsep),
        },
        "working_directory": manifest["job"]["cwd"],
        "requires_operator": True,
        "status": "compiled",
    }
    out.mkdir(parents=True)
    write(out / "plan.json", plan)
    return plan


def validate_collection(plan_dir, report_path, *, timeout=60) -> dict:
    plan_dir, report_path = Path(plan_dir), Path(report_path)
    if report_path.exists():
        raise FileExistsError(report_path)
    plan = json.loads((plan_dir / "plan.json").read_text())
    pinned = {
        plan["collection_config"]: plan["collection_config_sha256"],
        **plan["runtime_resources"],
    }
    if plan.get("held_start"):
        pinned[plan["held_start"]["path"]] = plan["held_start"]["sha256"]
        pinned[plan["held_start"]["module"]] = plan["held_start"]["module_sha256"]
    for resource, expected_hash in pinned.items():
        path = Path(resource)
        if not path.is_file() or sha(path) != expected_hash:
            raise ValueError(f"collection resource hash mismatch: {path}")
    env = os.environ.copy()
    env.update(plan["environment"])
    proc = subprocess.run(plan["validation_command"], cwd=plan["working_directory"], env=env,
                          capture_output=True, text=True, timeout=timeout)
    report = {"schema_version": "native-collection-validation-v1", "task_id": plan["task_id"],
              "plan_sha256": sha(plan_dir / "plan.json"), "returncode": proc.returncode,
              "status": "validated" if proc.returncode == 0 else "runtime_error",
              "stdout": proc.stdout, "stderr": proc.stderr}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write(report_path, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compile_one = sub.add_parser("compile")
    compile_one.add_argument("bundle", type=Path);compile_one.add_argument("sop_contract", type=Path)
    compile_one.add_argument("out", type=Path)
    validate = sub.add_parser("validate")
    validate.add_argument("plan", type=Path);validate.add_argument("report", type=Path)
    validate.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)
    if args.command == "compile":
        compile_native_collection(args.bundle, args.sop_contract, args.out)
    else:
        report = validate_collection(args.plan, args.report, timeout=args.timeout)
        return 0 if report["status"] == "validated" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
