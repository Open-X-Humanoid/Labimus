"""Paper main-table stage progress, kept separate from native detector weights."""
from __future__ import annotations

from copy import deepcopy
from math import isfinite


_CONTRACTS = {
    "101": {
        "stage_ids": ["A", "B", "C", "D", "E"],
        "stage_names": ["open", "place_boat", "close", "tare", "reopen"],
        "stage_weights": [0.15, 0.30, 0.15, 0.25, 0.15],
        "source": "user-confirmed-101-sp-20261022",
    },
    "106": {
        "stage_ids": ["A", "B", "C", "D"],
        "stage_names": ["grasp", "aspirate", "dispense", "place"],
        "stage_weights": [0.20, 0.30, 0.30, 0.20],
        "source": "user-confirmed-106-sp-20261026",
    },
    "108": {
        "stage_ids": ["A", "B", "C"],
        "stage_names": ["left_grasp", "handover", "right_place"],
        "stage_weights": [1 / 3, 1 / 3, 1 / 3],
        "source": "deployed-main-table-stage-recheck-20261027",
        "evaluator_protocol": "108_continuous_abc_support10mm_v6",
        "formal_protocol_authorized": "user-approved-v6-025kg-support10mm-collectionpose-20261023",
    },
}


def evaluation_contract(task_id: str) -> dict:
    try:
        contract = deepcopy(_CONTRACTS[str(task_id)])
    except KeyError as exc:
        raise ValueError(f"no main-table stage-progress contract for task {task_id!r}") from exc
    contract.update(
        task_id=str(task_id),
        weight_semantics="paper_main_table_stage_progress",
        native_detector_weights_are_distinct=True,
    )
    return contract


def _validate_cumulative(values, expected_length: int, *, upper=None):
    values = list(values)
    if len(values) != expected_length:
        raise ValueError(f"expected {expected_length} cumulative stage values")
    if any(isinstance(value, bool) is False and not isinstance(value, (int, float)) for value in values):
        raise ValueError("stage values must be numeric or boolean")
    numeric = [float(value) for value in values]
    if any(not isfinite(value) or value < 0 for value in numeric):
        raise ValueError("stage values must be finite and non-negative")
    if upper is not None and any(value > upper for value in numeric):
        raise ValueError("stage counts cannot exceed episode_count")
    if any(numeric[index] < numeric[index + 1] for index in range(len(numeric) - 1)):
        raise ValueError("stage completion must be cumulative")
    return numeric


def episode_stage_progress(task_id: str, completed_stages) -> float:
    contract = evaluation_contract(task_id)
    values = _validate_cumulative(completed_stages, len(contract["stage_weights"]), upper=1)
    if any(value not in (0.0, 1.0) for value in values):
        raise ValueError("episode stage completion values must be boolean")
    return sum(weight * value for weight, value in zip(contract["stage_weights"], values))


def aggregate_stage_counts(task_id: str, stage_counts, *, episode_count: int) -> dict:
    if not isinstance(episode_count, int) or isinstance(episode_count, bool) or episode_count <= 0:
        raise ValueError("episode_count must be a positive integer")
    contract = evaluation_contract(task_id)
    counts = _validate_cumulative(stage_counts, len(contract["stage_weights"]), upper=episode_count)
    if any(not value.is_integer() for value in counts):
        raise ValueError("stage counts must be integers")
    contributions = [weight * count / episode_count for weight, count in zip(contract["stage_weights"], counts)]
    return {
        **contract,
        "episode_count": episode_count,
        "stage_counts": [int(value) for value in counts],
        "stage_contributions": contributions,
        "sp": sum(contributions),
    }
