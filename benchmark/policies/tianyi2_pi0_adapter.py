# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""openpi embodiment adapter for the TianYi2 dual-arm / dual-hand robot.

Modeled on ``isaaclab_arena_openpi.policy.droid_adapter.Pi0DroidAdapter``:
the adapter is pure input-side wire formatting (``extract`` + ``pack_request``).
Deviations from the droid adapter, all forced by the user's trained pi0/pi05
server (see ``tools/train/pi0_transforms.py`` in the benchmark repo):

- 26-DOF state in pi0 "order 1" ``[l_arm(7), l_hand(6), r_arm(7), r_hand(6)]``,
  sliced by joint name out of the embodiment's 53-DOF ``robot_joint_pos`` term.
- a single ``camera_head`` image sent at native 720x1280 (the server resizes
  to 224 internally), NOT client-side resized like droid.
- no gripper term (dual dexterous hands live inside ``state``).

The pi0 -> Arena action-order-2 reorder is NOT done here; it stays in
``Tianyi2Pi0RemotePolicy`` so this adapter matches the droid contract exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from isaaclab_arena_openpi.policy.pi0_remote_policy import Pi0EmbodimentAdapter

from benchmark.configs.tianyi2_robot import (
    LEFT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_HAND_JOINTS,
)
from benchmark.utils import joint_reorder as jr
from benchmark.configs.tianyi2_hands import hand_spec

# pi0 "order 1" 26-joint name sequence: [l_arm(7), l_hand(6), r_arm(7), r_hand(6)]
ORDER1_JOINT_NAMES: list[str] = (
    list(LEFT_ARM_JOINTS)
    + list(LEFT_HAND_JOINTS)
    + list(RIGHT_ARM_JOINTS)
    + list(RIGHT_HAND_JOINTS)
)


@dataclass(frozen=True)
class Tianyi2Observation:
    """Per-env tensors needed to assemble a TianYi2 pi0 request."""

    state: np.ndarray  # (26,) H2 or (56,) H3 order-1 joint radians
    head_image: np.ndarray  # (3, 720, 1280) uint8 RGB CHW


class Tianyi2Pi0Adapter(Pi0EmbodimentAdapter):
    """Wire format for the user's TianYi2 pi0 / pi05 checkpoints."""

    # Match the benchmark client's ActionChunkBroker(action_horizon=50).
    open_loop_horizon_by_variant = {"pi05": 50, "pi0": 50}

    # Obs-group conventions, identical to the droid adapter:
    #   camera_obs  - set by isaaclab_arena.utils.cameras.make_camera_observation_cfg
    #   policy      - standard Isaac Lab ObservationsCfg group (concatenate_terms MUST be False)
    arena_camera_obs_group = "camera_obs"
    arena_policy_obs_group = "policy"
    arena_head_camera_key = "camera_head_rgb"
    arena_joint_pos_key = "robot_joint_pos"

    def __init__(self, hand: str = "h2") -> None:
        self.hand = hand
        self.joint_names = hand_spec(hand)["joint_names"]
        self.action_dim = hand_spec(hand)["action_dim"]
        # order-1 column indices into the (num_joints,) robot_joint_pos vector.
        # Resolved once from the robot articulation by the policy (needs env).
        self._order1_cols: list[int] | None = None

    def set_joint_index_map(self, robot: Any) -> None:
        """Resolve the selected hand's joints in the full joint vector.

        The embodiment exposes all robot joints in ``robot_joint_pos``; pi0 only
        wants the 26 arm+hand joints in order 1. Called once by the policy.
        """
        ids, _ = robot.find_joints(self.joint_names, preserve_order=True)
        assert len(ids) == self.action_dim, f"expected {self.action_dim} joints, got {len(ids)}"
        self._order1_cols = list(ids)

    def extract(self, observation: dict[str, Any], env_id: int) -> Tianyi2Observation:
        assert self._order1_cols is not None, "call set_joint_index_map(robot) before extract()"
        proprio = observation[self.arena_policy_obs_group]
        cam = observation[self.arena_camera_obs_group]
        joint_pos = proprio[self.arena_joint_pos_key][env_id].detach().cpu().numpy()
        state = joint_pos[self._order1_cols].astype(np.float32)
        rgb = cam[self.arena_head_camera_key][env_id].detach().cpu().numpy()  # (720,1280,3) uint8
        head_image = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.uint8)  # (3,720,1280)
        return Tianyi2Observation(state=state, head_image=head_image)

    def pack_request(self, extracted: Tianyi2Observation, language_instruction: str) -> dict[str, Any]:
        # No client-side resize: the user's serve_pi0 (TianyiInputs) resizes 720x1280 -> 224.
        return {
            "state": extracted.state,
            "images": {"camera_head": extracted.head_image},
            "prompt": language_instruction,
        }
