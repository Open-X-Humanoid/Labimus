from __future__ import annotations

import math
from typing import Any

from benchmark.configs.tianyi2_robot import TIANYI2_ROBOT_CONFIG

# xtele act_dict 取值顺序。第 i 个键（弧度）写入仿真第 i 个手部关节（l_ee_joint_name[i]）。
LEFT_HAND_TELECORE_KEYS = (
    "left_index_MPR_joint",
    "left_little_MPR_joint",
    "left_middle_MPR_joint",
    "left_ring_MPR_joint",
    "left_thumb_CMP_joint",
    "left_index_MCP_joint",
    "left_little_MCP_joint",
    "left_middle_MCP_joint",
    "left_ring_MCP_joint",
    "left_thumb_CMR_joint",
    "left_index_PIP_joint",
    "left_little_PIP_joint",
    "left_middle_PIP_joint",
    "left_ring_PIP_joint",
    "left_thumb_MCP_joint",
    "left_index_DIP_joint",
    "left_little_DIP_joint",
    "left_middle_DIP_joint",
    "left_ring_DIP_joint",
    "left_thumb_PIP_joint",
    "left_thumb_DIP_joint",
)
RIGHT_HAND_TELECORE_KEYS = tuple(name.replace("left_", "right_", 1) for name in LEFT_HAND_TELECORE_KEYS)

# Extra radians added to TeleCore-order hand commands before they go to sim.
REVO3_HAND_COMMAND_OFFSETS_RAD: dict[str, float] = {
    "left_thumb_CMR_joint": math.radians(60.0),
    "left_thumb_MCP_joint": math.radians(30.0),
}
REVO3_HAND_COMMAND_OFFSETS_RAD.update(
    {
        name.replace("left_", "right_", 1): delta
        for name, delta in tuple(REVO3_HAND_COMMAND_OFFSETS_RAD.items())
    }
)

_LEFT_EE_JOINT_NAME = (
    "left_index_MPR_joint",
    "left_index_MCP_joint",
    "left_index_PIP_joint",
    "left_index_DIP_joint",
    "left_little_MPR_joint",
    "left_little_MCP_joint",
    "left_little_PIP_joint",
    "left_little_DIP_joint",
    "left_middle_MPR_joint",
    "left_middle_MCP_joint",
    "left_middle_PIP_joint",
    "left_middle_DIP_joint",
    "left_ring_MPR_joint",
    "left_ring_MCP_joint",
    "left_ring_PIP_joint",
    "left_ring_DIP_joint",
    "left_thumb_CMP_joint",
    "left_thumb_CMR_joint",
    "left_thumb_MCP_joint",
    "left_thumb_PIP_joint",
    "left_thumb_DIP_joint",
)

TIANYI2_REVO3_ROBOT_CONFIG: dict[str, Any] = {
    **TIANYI2_ROBOT_CONFIG,
    "usd_path": "assets/usds/tianyi_2_revo3_v1_pitch_17/tianyi_2_revo3_v1_pitch_17.usd",
    "l_ee_joint_name": _LEFT_EE_JOINT_NAME,
    "r_ee_joint_name": tuple(name.replace("left_", "right_", 1) for name in _LEFT_EE_JOINT_NAME),
}

if len(LEFT_HAND_TELECORE_KEYS) != len(TIANYI2_REVO3_ROBOT_CONFIG["l_ee_joint_name"]):
    raise ValueError("LEFT_HAND_TELECORE_KEYS and l_ee_joint_name must have the same length.")
if len(RIGHT_HAND_TELECORE_KEYS) != len(TIANYI2_REVO3_ROBOT_CONFIG["r_ee_joint_name"]):
    raise ValueError("RIGHT_HAND_TELECORE_KEYS and r_ee_joint_name must have the same length.")

LEFT_HAND_JOINTS = list(TIANYI2_REVO3_ROBOT_CONFIG["l_ee_joint_name"])
RIGHT_HAND_JOINTS = list(TIANYI2_REVO3_ROBOT_CONFIG["r_ee_joint_name"])


def reorder_hand_values(
    values: list[float] | tuple[float, ...],
    source_joint_names: tuple[str, ...] | list[str],
    dest_joint_names: tuple[str, ...] | list[str],
) -> list[float]:
    """Reindex a hand vector from ``source_joint_names`` order into ``dest_joint_names`` order."""
    if len(values) != len(source_joint_names):
        return [float(value) for value in values]
    by_name = {name: float(values[index]) for index, name in enumerate(source_joint_names)}
    return [by_name.get(name, 0.0) for name in dest_joint_names]


def offset_revo3_hand_commands(
    command: dict[str, list[float]],
    left_joint_names: list[str] | None,
    right_joint_names: list[str] | None,
) -> dict[str, list[float]]:
    """Add Revo3 extra radians to TeleCore-order left/right hand commands."""
    if left_joint_names is None or right_joint_names is None:
        return command
    for side, joint_names in (("left_hand", left_joint_names), ("right_hand", right_joint_names)):
        values = command.get(side)
        if not isinstance(values, list):
            continue
        values = list(values)
        for index, name in enumerate(joint_names):
            if index >= len(values):
                break
            delta = REVO3_HAND_COMMAND_OFFSETS_RAD.get(name)
            if delta is not None:
                values[index] = float(values[index]) + delta
        command[side] = values
    return command


__all__ = [
    "LEFT_HAND_JOINTS",
    "LEFT_HAND_TELECORE_KEYS",
    "REVO3_HAND_COMMAND_OFFSETS_RAD",
    "RIGHT_HAND_JOINTS",
    "RIGHT_HAND_TELECORE_KEYS",
    "TIANYI2_REVO3_ROBOT_CONFIG",
    "offset_revo3_hand_commands",
    "reorder_hand_values",
]
