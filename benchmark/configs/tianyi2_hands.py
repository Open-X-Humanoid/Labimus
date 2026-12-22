"""H2 and H3 joint contracts for inference.

H2 is the 26-D BrainCo2 hand. H3 is the 56-D hand used by task 109:
left arm 7, left hand 21, right arm 7, right hand 21, canonical order.
Names match ``control_contract.json`` schema ``tianyi2_h3_absolute_joint_positions_v1``.
"""
from __future__ import annotations

from benchmark.configs.tianyi2_robot import (
    LEFT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_HAND_JOINTS,
)

H3_LEFT_HAND = (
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
H3_RIGHT_HAND = tuple(name.replace("left_", "right_", 1) for name in H3_LEFT_HAND)

HANDS = {
    "h2": {
        "action_dim": 26,
        "hand_dof": 6,
        "joint_names": list(LEFT_ARM_JOINTS) + list(LEFT_HAND_JOINTS) + list(RIGHT_ARM_JOINTS) + list(RIGHT_HAND_JOINTS),
        "group_sizes": {"left_arm": 7, "left_hand": 6, "right_arm": 7, "right_hand": 6},
    },
    "h3": {
        "action_dim": 56,
        "hand_dof": 21,
        "joint_names": list(LEFT_ARM_JOINTS) + list(H3_LEFT_HAND) + list(RIGHT_ARM_JOINTS) + list(H3_RIGHT_HAND),
        "group_sizes": {"left_arm": 7, "left_hand": 21, "right_arm": 7, "right_hand": 21},
    },
}


def hand_spec(hand: str) -> dict:
    if hand not in HANDS:
        raise ValueError(f"hand must be h2 or h3, got {hand!r}")
    return HANDS[hand]


def hand_for_action_dim(action_dim: int) -> str:
    if action_dim == 26:
        return "h2"
    if action_dim == 56:
        return "h3"
    raise ValueError(f"action dim must be 26 (h2) or 56 (h3), got {action_dim}")


def action_dim_from_policy(policy) -> int:
    features = getattr(getattr(policy, "config", None), "output_features", None)
    if not isinstance(features, dict) or "action" not in features:
        return 26
    dim = int(features["action"].shape[0])
    hand_for_action_dim(dim)
    return dim
