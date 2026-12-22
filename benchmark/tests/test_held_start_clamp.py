import pytest

from labimus.evaluation.held_start import clamp_joint_positions


def test_clamps_only_rounding_sized_joint_limit_excursions():
    result, adjustments = clamp_joint_positions({"joint": 1.0005, "inside": 0.2}, {"joint": (-1, 1)})
    assert result == {"joint": 1.0, "inside": 0.2}
    assert adjustments[0]["joint"] == "joint"
    assert adjustments[0]["delta_rad"] == pytest.approx(0.0005)


def test_rejects_joint_limit_excursion_beyond_rounding_tolerance():
    with pytest.raises(ValueError, match="rounding tolerance"):
        clamp_joint_positions({"joint": 1.01}, {"joint": (-1, 1)})
