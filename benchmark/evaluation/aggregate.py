# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Aggregate per-run eval result JSONs into a benchmark summary.

Each run of ``eval_tianyi2.py`` writes one result JSON:

    {"task": ..., "policy": ..., "seed": ..., "num_episodes": N,
     "metrics": {"success_rate": ..., "revolute_joint_moved_rate": ...}, ...}

This reads a directory of such files and reports, per ``(task, policy, base_mode)`` group,
the mean of each metric across runs plus the run/episode counts. Pure stdlib so
it runs anywhere (no Isaac); the matrix runner calls it after a sweep.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from typing import Any


def _load_results(results_dir: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(path) == "summary.json" or path.endswith(".launch.json"):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                runs.append(json.load(f))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aggregate] skip unreadable {path}: {exc}")
    return runs


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average within a base protocol; legacy unspecified physics stays separate."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[(run.get("task", "?"), run.get("policy", "?"), run.get('base_mode', 'unspecified'))].append(run)

    summary: dict[str, Any] = {"groups": []}
    for (task, policy, base_mode), grp in sorted(groups.items()):
        metric_sums: dict[str, float] = defaultdict(float)
        metric_counts: dict[str, int] = defaultdict(int)
        episodes = 0
        seeds: list[Any] = []
        for run in grp:
            episodes += int(run.get("num_episodes_run", run.get("num_episodes", 0)) or 0)
            seeds.append(run.get("seed"))
            for name, value in (run.get("metrics") or {}).items():
                metric_sums[name] += float(value)
                metric_counts[name] += 1
        metrics_mean = {name: metric_sums[name] / metric_counts[name] for name in metric_sums}
        summary["groups"].append(
            {
                "task": task,
                "policy": policy,
                "base_mode": base_mode,
                "num_runs": len(grp),
                "total_episodes": episodes,
                "seeds": seeds,
                "metrics_mean": metrics_mean,
            }
        )
    return summary


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _pstdev(values: list[float]) -> float:
    """Population standard deviation, matching numpy's default ``np.std`` (ddof=0)."""
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def aggregate_episodes(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-episode records -> one row per (task, condition, baseline, seed, base_mode).

    Ports ``tools/aggregate_results.py`` from the benchmark repo, which is where
    the paper's episode-set statistics live:

        S        = mean success                                   (all tiers)
        P        = |{i : S_i = 1 and e_i <= tau}| / N             (eq:precision_pass)
        P_cond   = |{i : S_i = 1 and e_i <= tau}| / |{i : S_i=1}|  (eq:precision_cond)
        SP       = mean per-episode step progress                 (eq:step_progress)
        SP^(k)   = mean per-episode per-stage step progress        (eq:sp_stage)

    ``precision_pass`` is written by the task only on episodes that succeeded, so
    counting it directly realizes the conjunction in eq:precision_pass. Percentages
    and rounding follow the original so the two implementations are comparable
    value-for-value.
    """
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in episodes:
        groups[
            (
                record.get("task", ""),
                record.get("condition", "standard"),
                record.get("baseline", ""),
                record.get("seed", 0),
                record.get('base_mode', 'unspecified'),
            )
        ].append(record)

    rows: list[dict[str, Any]] = []
    for (task, condition, baseline, seed, base_mode), eps in sorted(groups.items(), key=lambda kv: str(kv[0])):
        n = len(eps)
        n_success = sum(1 for e in eps if e.get("success", False))
        row: dict[str, Any] = {
            "task": task,
            "condition": condition,
            "baseline": baseline,
            "seed": seed,
            "base_mode": base_mode,
            "tier": eps[0].get("tier", 1),
            "n_episodes": n,
            "S%": round(100.0 * n_success / n, 1) if n > 0 else 0.0,
        }

        if row["tier"] >= 2:
            prec_eps = [e for e in eps if e.get("precision_pass") is not None]
            n_prec_pass = sum(1 for e in prec_eps if e.get("precision_pass", False))
            errors = [e["precision_error"] for e in eps if e.get("precision_error") is not None]
            row.update(
                {
                    "P_all%": round(100.0 * n_prec_pass / n, 1) if n > 0 else None,
                    "P_cond%": round(100.0 * n_prec_pass / n_success, 1) if n_success > 0 else None,
                    "error_mean": round(_mean(errors), 3) if errors else None,
                    "error_std": round(_pstdev(errors), 3) if errors else None,
                    "error_unit": eps[0].get("precision_error_unit"),
                }
            )

        if task in ("109-stirrer-activation", "109-start_the_mixer"):
            # The stirrer records displayed speed separately from button success.
            # P is their conjunction; missing readings are unknown, not failures.
            quality = [e for e in eps if type(e.get("motor_rpm_pass")) is bool]
            complete_quality = len(quality) == n
            passed = sum(bool(e.get("success")) and e["motor_rpm_pass"] for e in quality)
            errors = [abs(float(e["motor_rpm"]) - 300.0) for e in eps
                      if e.get("success") and isinstance(e.get("motor_rpm"), (int, float))
                      and not isinstance(e["motor_rpm"], bool) and math.isfinite(e["motor_rpm"])]
            row.update({
                "P_all%": round(100.0 * passed / n, 1) if n and complete_quality else None,
                "P_cond%": round(100.0 * passed / n_success, 1) if n_success and complete_quality else None,
                "quality_observations": len(quality),
                "error_mean": round(_mean(errors), 3) if errors else None,
                "error_std": round(_pstdev(errors), 3) if errors else None,
                "error_unit": "rpm",
            })

        sop_eps = [e for e in eps if e.get("step_score") is not None]
        if sop_eps:
            row["SP"] = round(sum(e.get("step_score", 0.0) for e in sop_eps) / n, 3)
            stage_sps: dict[str, list[float]] = defaultdict(list)
            for e in sop_eps:
                for stage, sp_val in (e.get("sp_by_stage") or {}).items():
                    stage_sps[stage].append(sp_val)
            if stage_sps:
                row["SP_stage"] = {
                    stage: round(_mean(vals), 3) for stage, vals in stage_sps.items()
                }

        rows.append(row)
    return rows


def collect_episodes(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every per-episode row across the runs, from the results files or their JSONL.

    Prefers the inlined rows; falls back to the JSONL a run pointed at, which is
    what survives when a run died before writing its results file.
    """
    episodes: list[dict[str, Any]] = []
    for run in runs:
        rows = run.get("episodes")
        if rows:
            episodes.extend(rows)
            continue
        path = run.get("episodes_path")
        if not path or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            episodes.extend(json.loads(line) for line in f if line.strip())
    return episodes


def format_paper_table(rows: list[dict[str, Any]]) -> str:
    """The paper's per-condition table: S, P, P_cond, error stats, SP."""
    if not rows:
        return "(no per-episode rows; P / P_cond unavailable)"
    header = (
        f"{'task':<34} {'condition':<10} {'baseline':<10} {'base_mode':<11} {'seed':>4} {'N':>4} "
        f"{'S%':>6} {'P%':>6} {'P|S%':>6} {'err':>8} {'SP':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        fmt = lambda v, w, p=1: (f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}")  # noqa: E731
        err = r.get("error_mean")
        err_str = f"{err:>8.2f}" if isinstance(err, (int, float)) else f"{'-':>8}"
        lines.append(
            f"{str(r['task'])[:34]:<34} {str(r['condition']):<10} {str(r['baseline'])[:10]:<10} "
            f"{r.get('base_mode', 'unspecified'):<11} "
            f"{str(r['seed']):>4} {r['n_episodes']:>4} "
            f"{fmt(r.get('S%'), 6)} {fmt(r.get('P_all%'), 6)} {fmt(r.get('P_cond%'), 6)} "
            f"{err_str} {fmt(r.get('SP'), 6, 3)}"
        )
    unit = next((r.get("error_unit") for r in rows if r.get("error_unit")), None)
    if unit:
        lines.append(f"(err = mean placement error, {unit})")
    return "\n".join(lines)


def format_table(summary: dict[str, Any]) -> str:
    lines = [f"{'task':<32} {'policy':<16} {'base_mode':<11} {'runs':>4} {'eps':>4} {'success_rate':>12}"]
    lines.append("-" * 72)
    for g in summary["groups"]:
        sr = g["metrics_mean"].get("success_rate")
        sr_str = f"{sr:.3f}" if sr is not None else "-"
        lines.append(f"{g['task']:<32} {g['policy']:<16} {g.get('base_mode', 'unspecified'):<11} {g['num_runs']:>4} {g['total_episodes']:>4} {sr_str:>12}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate eval_tianyi2 result JSONs.")
    parser.add_argument("results_dir", help="Directory containing per-run *.json result files.")
    parser.add_argument("--out", default=None, help="Write summary JSON here (default: <results_dir>/summary.json).")
    args = parser.parse_args()

    runs = _load_results(args.results_dir)
    summary = aggregate(runs)
    summary["num_result_files"] = len(runs)

    episodes = collect_episodes(runs)
    summary["num_episodes_logged"] = len(episodes)
    summary["paper_rows"] = aggregate_episodes(episodes)

    out_path = args.out or os.path.join(args.results_dir, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(format_table(summary))
    print()
    print(format_paper_table(summary["paper_rows"]))
    print(f"\n[aggregate] {len(runs)} run file(s), {len(episodes)} episode(s) -> {out_path}")


if __name__ == "__main__":
    main()
