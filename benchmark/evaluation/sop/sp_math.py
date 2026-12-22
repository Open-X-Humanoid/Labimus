# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Step-progress scoring -- the paper's SP and SP^(k), as pure functions.

Extracted from the benchmark's ``ProtocolMonitor`` so the scoring can be unit
tested without a simulator and reused by the Arena metric. The original mixes
this arithmetic with runtime state (timeouts, step activation); only the
arithmetic lives here, and it is kept numerically identical -- including where
the original rounds and where it does not, since a parity test compares raw
values.

Paper (Sec. 4):

    SP        = sum_j w_j * 1[step_j passes]                              (eq:step_progress)
    SP^(k)    = sum_{j in S_k} w_j * 1[...] / sum_{j in S_k} w_j          (eq:sp_stage)

Step weights are validated to sum to 1.0 by the DSL validator, so SP is in [0, 1].
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

UNSTAGED_KEY = "_unstaged"


def compute_sp(spec: Any, completed_steps: Iterable[str]) -> float:
    """SP: SOP-weighted fraction of passed steps. Not rounded (matches the original)."""
    completed = set(completed_steps)
    return sum(step.weight for step in spec.steps if step.name in completed)


def compute_sp_by_stage(
    spec: Any, completed_steps: Iterable[str], round_digits: int | None = 4
) -> Dict[str, float]:
    """SP^(k) per stage, renormalized by each stage's total weight.

    Steps without a stage fall into ``_unstaged``. A stage whose weights sum to
    zero yields 0.0 rather than dividing by zero.

    ``round_digits`` defaults to 4 to stay bit-comparable with the original
    implementation, which is what the parity gate checks and what gets reported.
    Pass ``None`` when the value feeds further arithmetic: recombining rounded
    stage values into SP accumulates up to ~5e-5 of error, which matters if the
    Arena port scores per stage and rebuilds SP from those scores.
    """
    completed = set(completed_steps)
    stage_pass: Dict[str, float] = {}
    stage_total: Dict[str, float] = {}
    for step in spec.steps:
        key = step.stage or UNSTAGED_KEY
        stage_total[key] = stage_total.get(key, 0.0) + step.weight
        if step.name in completed:
            stage_pass[key] = stage_pass.get(key, 0.0) + step.weight
    out: Dict[str, float] = {}
    for key, total in stage_total.items():
        value = stage_pass.get(key, 0.0) / total if total > 0 else 0.0
        out[key] = round(value, round_digits) if round_digits is not None else value
    return out


def score_breakdown(spec: Any, completed_steps: Iterable[str]) -> Dict[str, float]:
    """Per-step contribution: the step's weight if passed, else 0.0."""
    completed = set(completed_steps)
    return {
        step.name: (step.weight if step.name in completed else 0.0)
        for step in spec.steps
    }


def stage_weights(spec: Any) -> Dict[str, float]:
    """Total weight per stage. ``SP == sum_k stage_weights[k] * SP^(k)``."""
    totals: Dict[str, float] = {}
    for step in spec.steps:
        key = step.stage or UNSTAGED_KEY
        totals[key] = totals.get(key, 0.0) + step.weight
    return totals


def check_ordering_compliance(spec: Any, completion_order: Sequence[str]) -> bool:
    """Whether the observed completion order matches ``ordering.required_sequence``.

    Diagnostic only -- the paper does not score ordering, and neither does this.
    """
    if not spec.ordering:
        return True
    required_seq = spec.ordering.get("required_sequence", [])
    if not required_seq:
        return True
    for i, step_name in enumerate(completion_order):
        expected = required_seq[i] if i < len(required_seq) else None
        if expected and step_name != expected:
            return False
    return True


def violation_details(spec: Any, completion_order: Sequence[str]) -> List[Dict[str, Any]]:
    """Positions where the completion order departs from the required sequence."""
    violations: List[Dict[str, Any]] = []
    if not spec.ordering:
        return violations
    required_seq = spec.ordering.get("required_sequence", [])
    for i, step_name in enumerate(completion_order):
        expected = required_seq[i] if i < len(required_seq) else None
        if expected and step_name != expected:
            violations.append(
                {
                    "type": "ordering_violation",
                    "expected_step": expected,
                    "actual_step": step_name,
                    "position": i,
                }
            )
    return violations
