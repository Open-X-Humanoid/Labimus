import pytest
from benchmark.evaluation.paper_frozen_scoring import (
    PAPER_WORKFLOW_WEIGHTS,
    score_paper_workflow,
)


def test_paper_weights_are_frozen_and_normalized():
    assert PAPER_WORKFLOW_WEIGHTS["01"] == {
        "open_balance_door": 0.15,
        "place_weigh_boat": 0.30,
        "close_balance_door": 0.15,
        "press_tare": 0.25,
        "open_balance_door_2": 0.15,
    }
    assert PAPER_WORKFLOW_WEIGHTS["06"] == {
        "grasp": 0.20,
        "aspirate": 0.30,
        "dispense": 0.30,
        "return": 0.20,
    }
    assert PAPER_WORKFLOW_WEIGHTS["08"] == {
        "left_grasp": pytest.approx(1 / 3),
        "handover": pytest.approx(1 / 3),
        "right_place": pytest.approx(1 / 3),
    }
    assert all(sum(w.values()) == pytest.approx(1) for w in PAPER_WORKFLOW_WEIGHTS.values())


def test_101_scores_completion_indicators_without_mutating_legacy_row():
    row = {"step_score": 0.1818, "completed_steps": {"open_balance_door": True, "place_weigh_boat": False,
        "close_balance_door": True, "press_tare": False, "open_balance_door_2": False}}
    before = dict(row)
    result = score_paper_workflow("01", row["completed_steps"], terminal_state_passed=False)
    assert result["sp"] == pytest.approx(0.30)
    assert result["success"] is False
    assert row == before


def test_06_and_08_stage_weights_score_paper_contract():
    assert score_paper_workflow("06", {"grasp": True, "aspirate": True, "dispense": False, "return": False},
                                terminal_state_passed=False)["sp"] == pytest.approx(0.50)
    assert score_paper_workflow("08", {"left_grasp": True, "handover": True, "right_place": False},
                                terminal_state_passed=False)["sp"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("completed", [{}, {"grasp": 1}, {"grasp": True, "aspirate": False}])
def test_unknown_missing_or_non_boolean_stage_evidence_is_rejected(completed):
    with pytest.raises(ValueError):
        score_paper_workflow("06", completed, terminal_state_passed=False)


def test_success_requires_all_steps_and_terminal_state():
    complete = {"left_grasp": True, "handover": True, "right_place": True}
    assert score_paper_workflow("08", complete, terminal_state_passed=False)["success"] is False
    assert score_paper_workflow("08", complete, terminal_state_passed=True)["success"] is True
