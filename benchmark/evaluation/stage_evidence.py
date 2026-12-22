"""JSON-safe SOP stage evidence extracted from the runtime tracker."""

from __future__ import annotations


def tracker_stage_events(tracker, env_id: int) -> list[dict[str, object]]:
    """Serialize exact pass/fail bits and frozen stage metadata for one episode."""
    events = []
    for index, step in enumerate(tracker.spec.steps):
        passed = tracker.passed[env_id][index]
        failed = tracker.failed[env_id][index]
        events.append({
            "name": step.name,
            "stage": step.stage,
            "weight": float(step.weight),
            "completed": bool(passed.item() if hasattr(passed, "item") else passed),
            "failed": bool(failed.item() if hasattr(failed, "item") else failed),
        })
    return events


def continuous_108_stage_events(report: dict[str, object]) -> list[dict[str, object]]:
    """Serialize the independent native ABC v6 audit result for task 108."""
    completed = report.get("completed")
    times = report.get("completion_times_s")
    if not isinstance(completed, (list, tuple)) or len(completed) != 3:
        raise ValueError("108 ABC report must contain exactly three completion bits")
    if not isinstance(times, dict) or any(name not in times for name in "ABC"):
        raise ValueError("108 ABC report must contain A/B/C completion times")
    names = ("left_grasp", "handover", "right_place")
    rows = []
    for index, (stage, letter) in enumerate(zip(names, "ABC", strict=True)):
        done = bool(completed[index])
        timestamp = times[letter]
        if done != (timestamp is not None):
            raise ValueError(f"108 ABC stage {letter} completion/time mismatch")
        rows.append({
            "name": stage,
            "stage": letter,
            "weight": 1.0 / 3.0,
            "completed": done,
            "failed": bool(report.get("status") == "failure" and report.get("first_failed_stage") == letter),
            "completion_time_s": timestamp,
            "protocol": report.get("protocol"),
            "evidence_source": "native_108_abc_v6",
        })
    return rows
