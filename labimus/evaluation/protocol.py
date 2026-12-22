"""Lifecycle contract shared by atomic and workflow evaluation."""
from __future__ import annotations

from enum import Enum


class EvaluationMode(str, Enum):
    ATOMIC = "atomic"
    WORKFLOW = "workflow"


def default_workflow_language_mode(policy: str) -> str:
    """Direct and Labimus ACT/DP paths are vision-action policies."""
    return "va" if policy in ("act", "dp", "act_labimus", "dp_labimus") else "global_workflow"


def validate_reset_lifecycle(mode: EvaluationMode | str, reset_count: int, episode_count: int) -> None:
    mode = EvaluationMode(mode)
    # Count resets for entered episodes, excluding a runner's unused cleanup
    # reset after its last terminal transition. SOP stages are not episodes.
    if any(type(value) is not int or value<1 for value in (reset_count,episode_count)):
        raise ValueError('Reset and episode counts must be positive integers')
    expected = episode_count
    if reset_count != expected:
        raise ValueError(f"{mode.value} evaluation requires {expected} policy reset(s), got {reset_count}")
