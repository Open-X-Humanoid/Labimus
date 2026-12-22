# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Arena raw obs dict (order-2, 53-DOF robot_joint_pos) -> LabimusObservation
(order-1, 26-DOF state).

Joint-name -> column resolution reuses ``ORDER1_JOINT_NAMES`` from
``benchmark.policies.tianyi2_pi0_adapter`` and calls ``robot.find_joints`` exactly
the way ``Tianyi2Pi0Adapter.set_joint_index_map`` does, so this adapter and the
existing pi0 adapter cannot disagree on which 26 columns are "order-1" -- they
resolve the same list against the same API.

Scoped to num_envs == 1 for Spec-01 (see docs/superpowers/plans -- this is a new
restriction introduced by this adapter, not one inherited from Tianyi2Pi0Adapter,
which loops over arbitrary num_envs).
"""
from __future__ import annotations

from typing import Any

import torch

from benchmark.configs.tianyi2_hands import hand_spec
from labimus.interfaces.observation import LabimusObservation, TaskContext


class ArenaObservationAdapter:
    arena_camera_obs_group = "camera_obs"
    arena_policy_obs_group = "policy"
    arena_head_camera_key = "camera_head_rgb"
    arena_joint_pos_key = "robot_joint_pos"

    def __init__(self, hand: str = "h2", *, image_color: str = "rgb") -> None:
        spec = hand_spec(hand)
        if image_color not in ("rgb", "legacy_bgr"):
            raise ValueError("image_color must be rgb or legacy_bgr")
        self.image_color = image_color
        self.joint_names = list(spec["joint_names"])
        self.action_dim = spec["action_dim"]
        self._order1_cols: list[int] | None = None

    def to_labimus_observation(
        self, observation: dict[str, Any], env: Any, task_context: TaskContext
    ) -> LabimusObservation:
        num_envs = env.unwrapped.num_envs
        assert num_envs == 1, f"ArenaObservationAdapter (Spec-01) only supports num_envs==1, got {num_envs}"

        if self._order1_cols is None:
            robot = env.unwrapped.scene["robot"]
            ids, _ = robot.find_joints(self.joint_names, preserve_order=True)
            assert len(ids) == self.action_dim, f"expected {self.action_dim} order-1 joints, got {len(ids)}"
            self._order1_cols = list(ids)

        proprio = observation[self.arena_policy_obs_group]
        cam = observation[self.arena_camera_obs_group]

        if self.arena_head_camera_key not in cam:
            raise KeyError(
                f"ArenaObservationAdapter: '{self.arena_head_camera_key}' missing from "
                f"camera_obs group (keys: {list(cam.keys())}); no silent fallback (Spec-01 §7)."
            )

        joint_pos = proprio[self.arena_joint_pos_key][0]  # (num_joints,)
        # Run on every control step, including cached-action steps. Checking only
        # at a model fetch can continue executing a chunk after physics diverges.
        # Passive joints belong to the same articulation even though the policy
        # receives only the26controlled joints.
        if not torch.isfinite(joint_pos).all():
            raise ValueError("Arena robot_joint_pos must be finite before requesting or replaying an action")
        state = joint_pos[self._order1_cols].to(dtype=torch.float32)  # (26,) order-1
        if not torch.isfinite(state).all():
            raise ValueError("Labimus state must remain finite after conversion to float32")

        rgb = cam[self.arena_head_camera_key][0]  # (H, W, 3) uint8, HWC
        if self.image_color == "legacy_bgr":
            rgb = rgb[..., [2, 1, 0]]
        head_image = rgb.permute(2, 0, 1).to(dtype=torch.uint8).contiguous()  # (3, H, W) CHW

        return LabimusObservation(images={"head": head_image}, state=state, task=task_context, timestamp=None)
