# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from dataclasses import MISSING
from typing import Any

from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from benchmark.configs.tienkung3_robot import TIENKUNG3_ROBOT_CONFIG
from benchmark.locomanipulation.tienkung3.actions import AgileBasedLowerBodyAction, TiangongOnnxLowerBodyAction
from benchmark.utils.paths import resolve_benchmark_path

_MISSING: Any = MISSING


@configclass
class AgileBasedLowerBodyActionCfg(ActionTermCfg):
    """Configuration for the lower body action term that is based on Agile lower body RL policy."""

    class_type: type[ActionTerm] = AgileBasedLowerBodyAction
    """The class type for the lower body action term."""

    joint_names: list[str] = _MISSING
    """The names of the joints to control."""

    obs_group_name: str = _MISSING
    """The name of the observation group to use."""

    policy_path: str = _MISSING
    """The path to the policy model."""

    policy_output_offset: float = 0.0
    """Offsets the output of the policy."""

    policy_output_scale: float = 1.0
    """Scales the output of the policy."""


@configclass
class TiangongOnnxLowerBodyActionCfg(ActionTermCfg):
    """Configuration for Tiangong lower-body ONNX policy action term."""

    class_type: type[ActionTerm] = TiangongOnnxLowerBodyAction
    """The class type for the lower body action term."""

    joint_names: list[str] = _MISSING
    """Joint names for lower-body policy in deterministic hbwalk order."""

    preserve_order: bool = True
    """Whether to preserve ordering from `joint_names` when resolving articulation joints."""

    onnx_model_path: str = _MISSING
    """Path to ONNX policy model."""

    obs_history_length: int = 1
    """How many timesteps of observation to stack for policy input (hbwalk expects 10)."""

    action_scale: float = 1.0
    """Scale applied to model output before adding offsets."""

    use_metadata_default_joint_pos: bool = True
    """Whether to use ONNX metadata default_joint_pos as output offset if available."""

    strict_metadata_joint_match: bool = False
    """If True, metadata joints must all map to controlled sim joints."""

    hbwalk_cfg_path: str = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["hbwalk_cfg_path"]).as_posix()
    """Path to hbwalk configuration yaml for kp/kd."""


def resolve_default_tienkung_hbwalk_model_path() -> str | None:
    """Resolve default Tiangong hbwalk ONNX path with env override."""
    # Keep backward compatibility with the previous typo and support the corrected variable name.
    if model_path := os.getenv("ISAACLAB_TIENKUNG_HBWALK_ONNX_PATH"):
        return model_path
    if model_path := os.getenv("ISAACLAB_TIENGKUNG_HBWALK_ONNX_PATH"):
        return model_path
    candidate = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["onnx_model_path"])
    if candidate.exists():
        return str(candidate)
    return None
