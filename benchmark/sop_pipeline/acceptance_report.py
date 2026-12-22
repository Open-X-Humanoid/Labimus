"""Combine SOP compilation and native replay evidence without changing native scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.sop_pipeline.deployed import sha, write
from benchmark.sop_pipeline.stage_progress import episode_stage_progress, evaluation_contract


def _completed_stages(native_result: dict, task_id: str, stage_ids: list[str]):
    completed = native_result.get("completed", native_result.get("completed_stages"))
    if completed is not None:
        return completed
    episodes = native_result.get("episodes") or []
    if len(episodes) != 1:
        return None
    episode = episodes[0]
    completed = episode.get("completed", episode.get("completed_stages"))
    if completed is not None:
        return completed
    if task_id == "106":
        progress = episode.get("task106_progress") or {}
        completed_ids = progress.get("completed_stages")
        if completed_ids is not None:
            completed_ids = set(completed_ids)
            return [stage_id in completed_ids for stage_id in stage_ids]
    return None


def build_acceptance_report(pipeline_dir, replay_report, out) -> dict:
    pipeline_dir, replay_report, out = Path(pipeline_dir), Path(replay_report), Path(out)
    validation_path = pipeline_dir / "validation.json"
    pipeline_path = pipeline_dir / "pipeline.json"
    validation = json.loads(validation_path.read_text())
    pipeline = json.loads(pipeline_path.read_text())
    replay = json.loads(replay_report.read_text())
    if validation.get("status") != "compiled" or pipeline.get("task_id") != validation.get("task_id"):
        raise ValueError("SOP pipeline compilation evidence is invalid")
    if replay.get("task_id") != validation.get("task_id"):
        raise ValueError("replay report task does not match SOP pipeline")
    execution_status = replay.get("status")
    if execution_status not in ("accepted", "rejected", "runtime_error"):
        raise ValueError("unsupported replay report status")
    task_id = validation["task_id"]
    stage_contract = evaluation_contract(task_id)
    native_result = replay.get("native_result") or {}
    completed_stages = _completed_stages(native_result, task_id, stage_contract["stage_ids"])
    main_table_stage_progress = {
        **stage_contract,
        "status": "available" if completed_stages is not None else "not_recorded",
        "completed_stages": completed_stages,
        "sp": episode_stage_progress(task_id, completed_stages) if completed_stages is not None else None,
    }
    if task_id == "108" and completed_stages is not None:
        actual_protocol = native_result.get("protocol")
        expected_protocol = stage_contract["evaluator_protocol"]
        if actual_protocol != expected_protocol:
            raise ValueError(f"108 stage evidence uses {actual_protocol!r}, expected {expected_protocol!r}")
    report = {
        "schema_version": "qwen-vl-pipeline-acceptance-v1",
        "task_id": validation["task_id"],
        "sop_parsing": {"status": "validated", "operation_count": validation["operation_count"]},
        "configuration": {"status": "compiled", "bundle_manifest_sha256": validation["bundle_manifest_sha256"],
                          "native_protocol_sha256": validation["native_protocol_sha256"]},
        "execution": {"status": execution_status, "pipeline_completed": execution_status in ("accepted", "rejected")},
        "native_task_success": True if execution_status == "accepted" else False if execution_status == "rejected" else None,
        "native_metrics": replay.get("native_metrics"),
        "main_table_stage_progress": main_table_stage_progress,
        "warnings": replay.get("trajectory_warnings", []),
        "evidence": {"pipeline_validation_sha256": sha(validation_path),
                     "pipeline_sha256": sha(pipeline_path), "replay_report_sha256": sha(replay_report)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path); parser.add_argument("replay_report", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    report = build_acceptance_report(args.pipeline, args.replay_report, args.out)
    return 0 if report["execution"]["pipeline_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
