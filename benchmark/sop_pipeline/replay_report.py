"""Build a provenance-preserving report from one native replay run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.sop_pipeline.deployed import load_deployed, sha, write


def build_replay_report(bundle, run_dir, out) -> dict:
    manifest = load_deployed(bundle)
    run_dir, out = Path(run_dir).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    request = json.loads((run_dir / "request.json").read_text())
    validation = json.loads((run_dir / "validation.json").read_text())
    bundle_hash = sha(Path(bundle) / "manifest.json")
    if (request.get("task_id") != manifest["task_id"] or request.get("mode") != "replay"
            or request.get("bundle_hash") != bundle_hash
            or validation.get("task_id", manifest["task_id"]) != manifest["task_id"]
            or validation.get("mode") != "replay" or validation.get("bundle_hash") != bundle_hash):
        raise ValueError("replay request/validation identity mismatch")
    trajectory = request.get("trajectory")
    if not isinstance(trajectory, dict) or not Path(trajectory.get("path", "")).is_file():
        raise ValueError("replay trajectory evidence is missing")
    if sha(trajectory["path"]) != trajectory.get("sha256"):
        raise ValueError("replay trajectory hash mismatch")

    status = validation.get("status")
    if status not in ("accepted", "rejected", "runtime_error"):
        raise ValueError(f"unsupported replay status: {status}")
    result = None
    result_path = run_dir / "result.json"
    if status in ("accepted", "rejected"):
        if not result_path.is_file() or sha(result_path) != validation.get("native_result_sha256"):
            raise ValueError("native result hash mismatch")
        result = json.loads(result_path.read_text())
    elif result_path.is_file() and validation.get("native_result_sha256"):
        if sha(result_path) != validation["native_result_sha256"]:
            raise ValueError("native result hash mismatch")
        result = json.loads(result_path.read_text())

    rows = result.get("episodes", []) if result else []
    event_evidence = [
        {key: row[key] for key in ("success", "failure_step", "step_score", "sp_by_stage",
                                    "completed_stages", "completion_times_s") if key in row}
        for row in rows
    ]
    artifacts = {str(path.relative_to(run_dir)): sha(path) for path in sorted(run_dir.rglob("*")) if path.is_file()}
    trajectory_warnings = []
    try:
        import h5py
        with h5py.File(trajectory["path"], "r") as demo:
            marker = demo.get("metadata/physically_continuous_verified")
            if marker is not None and not bool(marker[()]):
                trajectory_warnings.append("physical_continuity_unverified")
    except (OSError, ValueError):
        pass
    report = {
        "schema_version": "native-replay-report-v1",
        "task_id": manifest["task_id"],
        "status": status,
        "bundle_manifest_sha256": bundle_hash,
        "binding_validity": {
            "bundle_resources_verified": True,
            "trajectory_matched_fields": trajectory.get("provenance", {}).get("matched_fields", []),
            "trajectory_provenance_limitation": trajectory.get("provenance", {}).get("limitation"),
        },
        "trajectory": trajectory,
        "native_metrics": result.get("metrics") if result else None,
        "event_evidence": event_evidence,
        "native_result": result,
        "human_review": "not_reviewed",
        "artifacts": artifacts,
        "runtime": {"argv": request.get("argv"), "working_directory": request.get("cwd")},
        "error": validation.get("error") or validation.get("diagnostic_tail") if status == "runtime_error" else None,
        "metric_policy": "unchanged_native_evaluator",
        "trajectory_warnings": trajectory_warnings,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path);parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    report = build_replay_report(args.bundle, args.run, args.out)
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
