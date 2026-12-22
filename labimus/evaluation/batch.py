"""Serial, resumable one-scene evaluation. Dry-run unless --execute is supplied.

Each group describes one task/policy/checkpoint/training-seed/condition. Commands
are argv lists, never shell strings; use {results_out} and optional {attempt_dir}.
Pin checkpoint and scene versions in the manifest before formal evaluation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def validate_manifest(manifest):
    count = manifest.get("expected_per_group", 50)
    if type(count) is not int or count < 1:
        raise ValueError("expected_per_group must be a positive integer")
    ids, scenes = set(), defaultdict(set)
    for job in manifest.get("jobs", []):
        jid = job["id"]
        if not isinstance(jid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", jid):
            raise ValueError("invalid job id")
        if jid in ids:
            raise ValueError("duplicate job id")
        ids.add(jid)
        expected = job["expected"]
        if not all(k in expected for k in ("task", "scene_id", "seed")):
            raise ValueError("expected requires task, scene_id and seed")
        group = job["group"]
        if expected["scene_id"] in scenes[group]:
            raise ValueError("duplicate layout within group")
        scenes[group].add(expected["scene_id"])
        argv = job["argv"]
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError("argv must be a nonempty string list")
        if argv.count("{results_out}") != 1:
            raise ValueError("argv needs exactly one {results_out} argument")
        if not Path(job["cwd"]).is_absolute() or not Path(job["cwd"]).is_dir():
            raise ValueError("cwd must be an existing absolute directory")
    if not ids or any(len(v) != count for v in scenes.values()):
        raise ValueError(f"each group must contain exactly {count} distinct layouts")
    return count


def _save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def _read_result(path, job):
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError("result must be an object")
    rows = result.get("episodes", [])
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("expected exactly one completed episode")
    row = rows[0]
    if type(row.get("success")) is not bool:
        raise ValueError("success must be boolean")
    if any(row.get(k) != v for k, v in job["expected"].items()):
        raise ValueError("result identity differs from expected task/scene/seed/condition")
    if any(data.get(key) for data in (result, row)
           for key in ("metrics_error", "runtime_error", "exception")):
        raise ValueError("result reports a runtime error")
    return row


def _attempt(job, directory, timeout_s):
    result_path = directory / "results.json"
    argv = [s.replace("{results_out}", str(result_path)).replace("{attempt_dir}", str(directory))
            for s in job["argv"]]
    started = time.monotonic()
    record = {"status": "running", "argv": argv}
    _save(directory / "status.json", record)
    try:
        with (directory / "run.log").open("w") as log:
            proc = subprocess.Popen(argv, cwd=job["cwd"], env={**os.environ, **job.get("env", {})},
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout_s)
            except BaseException:
                # Kill the entire local process group, including simulator children.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        record["returncode"] = code
        if code != 0:
            record["status"] = "process_error"
        else:
            record["episode"] = _read_result(result_path, job)
            record["status"] = "valid"
    except subprocess.TimeoutExpired:
        record["status"] = "timeout"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        record.update(status="invalid_result", error=str(exc))
    finally:
        record["elapsed_s"] = time.monotonic() - started
        _save(directory / "status.json", record)
    return record


def run_batch(manifest, output, *, timeout_s=600, max_attempts=2):
    count = validate_manifest(manifest)
    if timeout_s <= 0 or max_attempts < 1:
        raise ValueError("positive timeout and max_attempts required")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        pin = output / "manifest.json"
        if pin.exists() and json.loads(pin.read_text())["sha256"] != identity:
            raise ValueError("manifest changed; use a new output directory")
        _save(pin, {"sha256": identity, "manifest": manifest})
        summary = {"manifest_sha256": identity, "groups": {}, "jobs": {}}
        for job in manifest["jobs"]:
            d = output / job["id"]
            d.mkdir(exist_ok=True)
            attempts = sorted(d.glob("attempt-*"))
            record = {"status": "pending"}
            # A completed task failure is a valid result and is never retried.
            for attempt in attempts:
                status = attempt / "status.json"
                record = json.loads(status.read_text()) if status.exists() else {"status": "interrupted"}
                if record["status"] == "valid":
                    record["episode"] = _read_result(attempt / "results.json", job)
                    break
            used = len(attempts)
            while record["status"] != "valid" and used < max_attempts:
                used += 1
                attempt = d / f"attempt-{used:03d}"
                attempt.mkdir()
                record = _attempt(job, attempt, timeout_s)
            summary["jobs"][job["id"]] = record
            g = summary["groups"].setdefault(job["group"], {
                "expected": count, "valid": 0, "successes": 0, "success_rate": None, "complete": False})
            if record["status"] == "valid":
                g["valid"] += 1
                g["successes"] += int(record["episode"]["success"])
            g["complete"] = g["valid"] == count
            # Never present a partial denominator as a completed 50-scene score.
            g["success_rate"] = g["successes"] / count if g["complete"] else None
            _save(output / "summary.json", summary)
        # Aggregate accepted episodes once per manifest group. Different training
        # seeds may use the same simulator seed and policy label; do not pool them.
        from benchmark.evaluation.aggregate import aggregate_episodes
        summary["paper_rows"] = []
        for group, counts in summary["groups"].items():
            if not counts["complete"]:
                continue
            episodes = [summary["jobs"][job["id"]]["episode"]
                        for job in manifest["jobs"] if job["group"] == group]
            simulation_seeds = sorted({episode["seed"] for episode in episodes})
            # The manifest group is the training replicate. Pool its layouts even
            # when they have different simulator RNG seeds, retaining those seeds
            # separately without altering the raw accepted episode records.
            pooled = [{**episode, "seed": None} for episode in episodes]
            summary["paper_rows"].extend(
                {**row, "batch_group": group, "simulation_seeds": simulation_seeds,
                 "seed": simulation_seeds[0] if len(simulation_seeds) == 1 else None}
                for row in aggregate_episodes(pooled)
            )
        _save(output / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    if not args.execute:
        print(f"Validated {len(manifest['jobs'])} jobs; dry-run, nothing launched.")
        return
    if args.output is None:
        parser.error("--execute requires --output")
    summary = run_batch(manifest, args.output, timeout_s=args.timeout_s, max_attempts=args.max_attempts)
    print(json.dumps(summary["groups"], indent=2))
    if not all(g["complete"] for g in summary["groups"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
