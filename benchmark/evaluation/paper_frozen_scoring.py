"""Paper-frozen SP scorer, separate from legacy runtime step_score fields.

This module scores already-validated per-stage booleans. It does not change task
predicates, episode execution, or historical result files.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

PAPER_WORKFLOW_WEIGHTS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "01": MappingProxyType({
        "open_balance_door": 0.15,
        "place_weigh_boat": 0.30,
        "close_balance_door": 0.15,
        "press_tare": 0.25,
        "open_balance_door_2": 0.15,
    }),
    "06": MappingProxyType({
        "grasp": 0.20,
        "aspirate": 0.30,
        "dispense": 0.30,
        "return": 0.20,
    }),
    "08": MappingProxyType({
        "left_grasp": 1.0 / 3.0,
        "handover": 1.0 / 3.0,
        "right_place": 1.0 / 3.0,
    }),
})


def score_paper_workflow(
    paper_procedure_id: str,
    completed_steps: Mapping[str, bool],
    *,
    terminal_state_passed: bool,
) -> dict[str, object]:
    """Calculate per-episode SP and terminal success from exact stage evidence.

    ``completed_steps`` must contain the exact stage names for the selected paper
    workflow. The caller preserves its original runtime score alongside this
    separately derived paper score.
    """
    try:
        weights = PAPER_WORKFLOW_WEIGHTS[paper_procedure_id]
    except KeyError:
        raise ValueError(f"unknown paper continuous procedure {paper_procedure_id!r}") from None
    if not isinstance(completed_steps, Mapping) or set(completed_steps) != set(weights):
        raise ValueError("stage evidence keys do not match the frozen paper contract")
    if any(type(value) is not bool for value in completed_steps.values()):
        raise ValueError("stage evidence must contain booleans")
    if type(terminal_state_passed) is not bool:
        raise ValueError("terminal_state_passed must be boolean")
    sp = sum(weights[name] for name, passed in completed_steps.items() if passed)
    success = all(completed_steps.values()) and terminal_state_passed
    return {"paper_procedure_id": paper_procedure_id, "sp": sp, "success": success}
