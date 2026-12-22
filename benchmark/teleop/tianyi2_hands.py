from __future__ import annotations

from typing import Any


_LEFT_HAND_TELECORE_KEYS = (
    "left_index_stretch",
    "left_middle_stretch",
    "left_pinky_stretch",
    "left_ring_stretch",
    "left_thumb_spread",
    "left_thumb_stretch",
)
_RIGHT_HAND_TELECORE_KEYS = (
    "right_index_stretch",
    "right_middle_stretch",
    "right_pinky_stretch",
    "right_ring_stretch",
    "right_thumb_spread",
    "right_thumb_stretch",
)


def flatten_numeric_leaves(payload: Any) -> dict[str, float]:
    """Collect numeric leaves from a nested TeleCore/xtele act_dict, keyed by the leaf name."""
    values: dict[str, float] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values[str(key)] = float(value)
                else:
                    _walk(value)

    _walk(payload)
    return values


def hands_from_stretch_keys(act_dict: dict[str, Any]) -> dict[str, list[float]]:
    """Revo2 / BrainCo2 TeleCore fields are degrees; the simulator expects radians."""
    import numpy as np

    def _hand_values(keys: tuple[str, ...]) -> list[float]:
        degrees = [float(act_dict.get(key, 0.0)) for key in keys]
        return np.deg2rad(degrees).tolist()

    return {
        "left_hand": _hand_values(_LEFT_HAND_TELECORE_KEYS),
        "right_hand": _hand_values(_RIGHT_HAND_TELECORE_KEYS),
    }


def hands_from_named_joints(
    act_dict: dict[str, Any],
    left_joint_names: list[str],
    right_joint_names: list[str],
) -> dict[str, list[float]]:
    """Read Revo3 commands from xtele act_dict by key order.

    Source key i is written to left_hand/right_hand[i] as radians (no deg2rad).
    """
    numeric = flatten_numeric_leaves(act_dict)

    def _hand_values(joint_names: list[str]) -> list[float]:
        return [float(numeric.get(name, 0.0)) for name in joint_names]

    return {
        "left_hand": _hand_values(left_joint_names),
        "right_hand": _hand_values(right_joint_names),
    }


def apply_tele_core_hands(
    command: dict[str, list[float]],
    act_dict: dict[str, Any],
    *,
    named_left_joints: list[str] | None = None,
    named_right_joints: list[str] | None = None,
) -> dict[str, list[float]]:
    if named_left_joints is not None and named_right_joints is not None:
        command.update(hands_from_named_joints(act_dict, named_left_joints, named_right_joints))
    else:
        command.update(hands_from_stretch_keys(act_dict))
    return command
