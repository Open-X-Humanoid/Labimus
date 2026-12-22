# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Reset terms that put scene articulations into a defined starting state.

``reset_scene_to_default`` restores an articulation's *default* joint positions,
and for the layout-spawned assets that default is whatever the USD was authored
with. The tare balance ships with its door authored open (~0.15 m), so every
episode -- the first one included -- began with the door past the 0.11 m threshold
and settled closed over the next few control steps. ``open_balance_door`` therefore
scored its 0.1818 for free, for every policy, before any action was taken (gate
N8b's idle baseline).

Fixing it at the asset layer would mean editing the shared asset resolver, whose
``actuators={}`` is also why ``reset_joint_targets=True`` cannot help here: with no
actuator, Isaac Lab never pushes joint targets to PhysX. So the starting state is
declared per eval task instead, next to the rest of that task's scene wiring.

This is a starting *state*, not a randomization: episodes must begin identically,
or S and SP measure the draw as much as the policy.
"""
from __future__ import annotations

from typing import Any, Dict

import torch


def enforce_joint_positions(
    env: Any, env_ids: torch.Tensor, joint_positions: Dict[str, Dict[str, float]]
) -> None:
    """Write named joints to fixed positions, with zero velocity.

    Args:
        env: the RL env.
        env_ids: envs being reset.
        joint_positions: ``{asset_name: {joint_name: position}}``.

    Velocity is zeroed alongside the position because the joints this exists for
    have no actuator holding them: a residual velocity would carry the joint back
    across its threshold within a few steps, which is the behaviour being fixed.

    Raises on an unknown asset or joint rather than skipping it. A typo here would
    otherwise restore nothing and hand the step back its free pass, silently.
    """
    for asset_name, joints in (joint_positions or {}).items():
        if asset_name not in env.scene.articulations:
            raise KeyError(
                f"reset: {asset_name!r} is not an articulation in the scene "
                f"(have: {sorted(env.scene.articulations)})"
            )
        asset = env.scene[asset_name]
        for joint_name, position in joints.items():
            joint_ids, _ = asset.find_joints(joint_name)
            if not joint_ids:
                raise KeyError(f"reset: joint {joint_name!r} not found on {asset_name!r}")
            count = (env_ids.numel(), 1)
            asset.write_joint_position_to_sim_index(
                position=torch.full(count, float(position), dtype=torch.float32, device=env.device),
                joint_ids=[joint_ids[0]],
                env_ids=env_ids,
            )
            asset.write_joint_velocity_to_sim_index(
                velocity=torch.zeros(count, dtype=torch.float32, device=env.device),
                joint_ids=[joint_ids[0]],
                env_ids=env_ids,
            )
