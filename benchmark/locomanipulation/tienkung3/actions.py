# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ast
import json
import os
from collections.abc import Sequence

import numpy as np
import torch
from typing import TYPE_CHECKING

from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io.torchscript import load_torchscript_model

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from benchmark.locomanipulation.tienkung3.action_cfg import (
        AgileBasedLowerBodyActionCfg,
        TiangongOnnxLowerBodyActionCfg,
    )


class AgileBasedLowerBodyAction(ActionTerm):
    """Action term that is based on Agile lower body RL policy."""

    cfg: AgileBasedLowerBodyActionCfg
    """The configuration of the action term."""

    _asset: Articulation
    """The articulation asset to which the action term is applied."""

    def __init__(self, cfg: AgileBasedLowerBodyActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Save the observation config from cfg
        self._observation_cfg = env.cfg.observations
        self._obs_group_name = cfg.obs_group_name

        # Load policy here if needed
        _temp_policy_path = retrieve_file_path(cfg.policy_path)
        self._policy = load_torchscript_model(_temp_policy_path, device=env.device)
        self._env = env

        # Find joint ids for the lower body joints
        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)

        # Get the scale and offset from the configuration
        self._policy_output_scale = torch.tensor(cfg.policy_output_scale, device=env.device)
        self._policy_output_offset = self._asset.data.default_joint_pos[:, self._joint_ids].clone()

        # Create tensors to store raw and processed actions
        self._raw_actions = torch.zeros(self.num_envs, len(self._joint_ids), device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, len(self._joint_ids), device=self.device)

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        """Lower Body Action: [vx, vy, wz, hip_height]"""
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _compose_policy_input(self, base_command: torch.Tensor, obs_tensor: torch.Tensor) -> torch.Tensor:
        """Compose the policy input by concatenating repeated commands with observations.

        Args:
            base_command: The base command tensor [vx, vy, wz, hip_height].
            obs_tensor: The observation tensor from the environment.

        Returns:
            The composed policy input tensor with repeated commands concatenated to observations.
        """
        # Get history length from observation configuration
        history_length = getattr(self._observation_cfg, self._obs_group_name).history_length
        # Default to 1 if history_length is None (no history, just current observation)
        if history_length is None:
            history_length = 1

        # Repeat commands based on history length and concatenate with observations
        repeated_commands = base_command.unsqueeze(1).repeat(1, history_length, 1).reshape(base_command.shape[0], -1)
        policy_input = torch.cat([repeated_commands, obs_tensor], dim=-1)

        return policy_input

    def process_actions(self, actions: torch.Tensor):
        """Process the input actions using the locomotion policy.

        Args:
            actions: The lower body commands.
        """

        # Extract base command from the action tensor
        # Assuming the base command [vx, vy, wz, hip_height]
        base_command = actions

        obs_tensor = self._env.obs_buf["lower_body_policy"]

        # Compose policy input using helper function
        policy_input = self._compose_policy_input(base_command, obs_tensor)

        joint_actions = self._policy.forward(policy_input)

        self._raw_actions[:] = joint_actions

        # Apply scaling and offset to the raw actions from the policy
        self._processed_actions = joint_actions * self._policy_output_scale + self._policy_output_offset

        # Clip actions if configured
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )

    def apply_actions(self):
        """Apply the actions to the environment."""
        # Store the raw actions
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)


class TiangongOnnxLowerBodyAction(ActionTerm):
    """Action term that runs Tiangong hbwalk lower-body ONNX inference."""

    cfg: TiangongOnnxLowerBodyActionCfg
    _asset: Articulation
    _HBWALK_AGENT_JOINT_NAMES = [
        "hip_pitch_l_joint",
        "hip_pitch_r_joint",
        "hip_roll_l_joint",
        "hip_roll_r_joint",
        "hip_yaw_l_joint",
        "hip_yaw_r_joint",
        "knee_pitch_l_joint",
        "knee_pitch_r_joint",
        "ankle_pitch_l_joint",
        "ankle_pitch_r_joint",
        "ankle_roll_l_joint",
        "ankle_roll_r_joint",
    ]
    _HBWALK_ENV_JOINT_NAMES = [
        "hip_pitch_l_joint",
        "hip_roll_l_joint",
        "hip_yaw_l_joint",
        "knee_pitch_l_joint",
        "ankle_pitch_l_joint",
        "ankle_roll_l_joint",
        "hip_pitch_r_joint",
        "hip_roll_r_joint",
        "hip_yaw_r_joint",
        "knee_pitch_r_joint",
        "ankle_pitch_r_joint",
        "ankle_roll_r_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
        "shoulder_pitch_l_joint",
        "shoulder_roll_l_joint",
        "shoulder_yaw_l_joint",
        "elbow_pitch_l_joint",
        "elbow_yaw_l_joint",
        "wrist_pitch_l_joint",
        "wrist_roll_l_joint",
        "shoulder_pitch_r_joint",
        "shoulder_roll_r_joint",
        "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint",
        "elbow_yaw_r_joint",
        "wrist_pitch_r_joint",
        "wrist_roll_r_joint",
    ]
    _HBWALK_DEFAULT_DOF_POS_ENV_ORDER = np.array(
        [-0.2, 0.0, 0.0, 0.42, -0.23, 0.0, -0.2, 0.0, 0.0, 0.42, -0.23, 0.0], dtype=np.float32
    )
    # Keep aligned with arena dex_hbwalk actuator constraints.
    _HBWALK_EFFORT_LIMIT = 300.0
    _HBWALK_VELOCITY_LIMIT = 60.0
    _HBWALK_ARMATURE = 0.03

    @staticmethod
    def _normalize_joint_name(name: str) -> str:
        return name.split("/")[-1].split(":")[-1]

    def _resolve_local_joint_index(self, joint_name: str) -> int | None:
        if joint_name in self._joint_name_to_local_idx:
            return self._joint_name_to_local_idx[joint_name]
        if joint_name in self._normalized_joint_name_to_local_idx:
            return self._normalized_joint_name_to_local_idx[joint_name]
        for local_idx, source_name in enumerate(self._sim_joint_names):
            normalized_name = self._normalize_joint_name(source_name)
            if normalized_name.endswith(joint_name) or source_name.endswith(joint_name):
                return local_idx
        return None

    @staticmethod
    def _parse_metadata_list(value: str, field_name: str) -> list[float] | list[str]:
        parsed = None
        if isinstance(value, (list, tuple, np.ndarray)):
            parsed = value
        elif isinstance(value, str):
            text = value.strip()
            if text == "":
                parsed = []
            else:
                try:
                    parsed = json.loads(text)
                except (json.JSONDecodeError, TypeError, ValueError):
                    try:
                        parsed = ast.literal_eval(text)
                    except (ValueError, SyntaxError):
                        # Fallback for loosely formatted metadata strings such as:
                        # "(hip_pitch_l_joint, hip_roll_l_joint, ...)" or "a,b,c".
                        compact = text.strip("[]()")
                        if "," in compact:
                            tokens = [tok.strip() for tok in compact.split(",")]
                        else:
                            tokens = compact.split()
                        parsed = [tok.strip("'\"") for tok in tokens if tok.strip()]
        else:
            parsed = value

        if isinstance(parsed, np.ndarray):
            parsed = parsed.tolist()
        elif isinstance(parsed, tuple):
            parsed = list(parsed)

        if not isinstance(parsed, list):
            raise ValueError(
                f"HBWALK metadata field `{field_name}` must parse to a sequence list/tuple, got {type(parsed).__name__}."
            )
        return parsed

    def _resolve_policy_output_offset_from_metadata(self, fallback_default_agent: np.ndarray) -> torch.Tensor:
        if not self.cfg.use_metadata_default_joint_pos:
            return torch.tensor(fallback_default_agent, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

        metadata = self._ort_session.get_modelmeta().custom_metadata_map or {}
        offset_keys = ("default_joint_pos", "default_dof_pos")
        names_keys = ("joint_names", "dof_names")

        offset_key = next((k for k in offset_keys if k in metadata), None)
        if offset_key is None:
            if self.cfg.strict_metadata_joint_match:
                raise ValueError(
                    "strict_metadata_joint_match=True but ONNX metadata has no default joint offsets. "
                    f"Available metadata keys: {sorted(metadata.keys())}"
                )
            return torch.tensor(fallback_default_agent, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

        parsed_offsets = self._parse_metadata_list(metadata[offset_key], offset_key)
        try:
            offset_values = [float(v) for v in parsed_offsets]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ONNX metadata `{offset_key}` must be numeric list.") from exc

        names_key = next((k for k in names_keys if k in metadata), None)
        aligned_offsets = fallback_default_agent.copy()

        if names_key is None:
            if len(offset_values) < len(self._HBWALK_AGENT_JOINT_NAMES):
                if self.cfg.strict_metadata_joint_match:
                    raise ValueError(
                        "strict_metadata_joint_match=True but metadata offsets are shorter than hbwalk joints: "
                        f"{len(offset_values)} < {len(self._HBWALK_AGENT_JOINT_NAMES)}"
                    )
            copy_count = min(len(offset_values), len(self._HBWALK_AGENT_JOINT_NAMES))
            aligned_offsets[:copy_count] = np.asarray(offset_values[:copy_count], dtype=np.float32)
            return torch.tensor(aligned_offsets, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

        parsed_names = self._parse_metadata_list(metadata[names_key], names_key)
        metadata_joint_names = [str(v) for v in parsed_names]
        if len(metadata_joint_names) != len(offset_values):
            raise ValueError(
                f"ONNX metadata `{names_key}` and `{offset_key}` length mismatch: "
                f"{len(metadata_joint_names)} vs {len(offset_values)}"
            )

        metadata_index = {}
        for idx, name in enumerate(metadata_joint_names):
            normalized = self._normalize_joint_name(name)
            metadata_index[name] = idx
            metadata_index[normalized] = idx

        missing_joints: list[str] = []
        for agent_idx, joint_name in enumerate(self._HBWALK_AGENT_JOINT_NAMES):
            resolved_idx = metadata_index.get(joint_name)
            if resolved_idx is None:
                resolved_idx = metadata_index.get(self._normalize_joint_name(joint_name))
            if resolved_idx is None:
                # fallback to suffix matching for namespaced metadata.
                for src_name, src_idx in metadata_index.items():
                    if src_name.endswith(joint_name):
                        resolved_idx = src_idx
                        break
            if resolved_idx is None:
                missing_joints.append(joint_name)
                continue
            aligned_offsets[agent_idx] = float(offset_values[resolved_idx])

        if missing_joints and self.cfg.strict_metadata_joint_match:
            raise ValueError(
                "strict_metadata_joint_match=True and metadata is missing hbwalk joints: "
                f"{missing_joints}"
            )

        return torch.tensor(aligned_offsets, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

    def __init__(self, cfg: TiangongOnnxLowerBodyActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._env = env

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("TiangongOnnxLowerBodyAction requires `onnxruntime`. Please install it in current env.") from exc

        model_path = retrieve_file_path(cfg.onnx_model_path)
        providers = ["CPUExecutionProvider"] if "cpu" in env.device else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(model_path, providers=providers)
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self._ort_output_name = self._ort_session.get_outputs()[0].name
        model_input_shape = self._ort_session.get_inputs()[0].shape
        model_output_shape = self._ort_session.get_outputs()[0].shape
        self._expected_input_batch = model_input_shape[0] if isinstance(model_input_shape[0], int) else None
        self._expected_input_dim = model_input_shape[-1] if isinstance(model_input_shape[-1], int) else None
        self._expected_output_dim = model_output_shape[-1] if isinstance(model_output_shape[-1], int) else None
        if self._expected_output_dim is not None and self._expected_output_dim != 12:
            raise ValueError(f"HBWALK ONNX output dim must be 12, got {self._expected_output_dim}.")

        self._joint_ids, self._sim_joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=cfg.preserve_order)
        if len(self._joint_ids) == 0:
            raise ValueError("No joints matched TiangongOnnxLowerBodyActionCfg.joint_names")
        self._joint_name_to_local_idx = {name: idx for idx, name in enumerate(self._sim_joint_names)}
        self._normalized_joint_name_to_local_idx = {
            self._normalize_joint_name(name): idx for idx, name in enumerate(self._sim_joint_names)
        }
        resolved_local_indices: list[int] = []
        missing_joints: list[str] = []
        for joint_name in self._HBWALK_AGENT_JOINT_NAMES:
            local_idx = self._resolve_local_joint_index(joint_name)
            if local_idx is None:
                missing_joints.append(joint_name)
                continue
            resolved_local_indices.append(local_idx)
        if missing_joints:
            raise ValueError(
                "HBWALK controlled joints missing in articulation: "
                f"{missing_joints}. Available joints (first 40): {self._sim_joint_names[:40]}"
            )

        # Reorder resolved joints to strict hbwalk agent order.
        self._joint_ids = [self._joint_ids[idx] for idx in resolved_local_indices]
        self._sim_joint_names = [self._sim_joint_names[idx] for idx in resolved_local_indices]

        self._joint_ids_tensor = torch.tensor(self._joint_ids, dtype=torch.long, device=self.device)
        env_to_agent = [self._HBWALK_ENV_JOINT_NAMES.index(name) for name in self._HBWALK_AGENT_JOINT_NAMES]
        default_agent = self._HBWALK_DEFAULT_DOF_POS_ENV_ORDER[env_to_agent]
        self._policy_output_offset = self._resolve_policy_output_offset_from_metadata(default_agent)
        self._policy_action_scale = torch.full((1, len(self._joint_ids)), float(self.cfg.action_scale), device=self.device)
        self._raw_actions = torch.zeros((self.num_envs, len(self._joint_ids)), device=self.device)
        self._processed_actions = self._policy_output_offset.clone()

        self._frame_dim = 45  # 3 ang vel + 3 gravity + 3 cmd + 12 dof_pos + 12 dof_vel + 12 last_action
        self._history_length = max(int(self.cfg.obs_history_length), 1)
        if self._expected_input_dim is not None:
            if self._expected_input_dim % self._frame_dim != 0:
                raise ValueError(
                    f"HBWALK ONNX input dim {self._expected_input_dim} is not divisible by frame dim {self._frame_dim}."
                )
            self._history_length = self._expected_input_dim // self._frame_dim
        if self._history_length != 10:
            raise ValueError(f"HBWALK history length must be 10, got {self._history_length}.")

        self._obs_history = torch.zeros((self.num_envs, self._history_length, self._frame_dim), device=self.device)
        self._is_first_obs = True
        self._last_policy_actions = torch.zeros((self.num_envs, len(self._joint_ids)), device=self.device)
        self._clip_observation = 100.0
        self._clip_action = 100.0
        self._pd_runtime_verify = os.getenv("TIENKUNG_LOWER_PD_VERIFY", "1") == "1"
        self._pd_runtime_verify_always = os.getenv("TIENKUNG_LOWER_PD_VERIFY_ALWAYS", "0") == "1"
        self._pd_runtime_verify_logged = False

        self._joint_stiffness_targets, self._joint_damping_targets = self._load_hbwalk_pd_targets()
        self._joint_effort_limits = torch.full(
            (self.num_envs, len(self._joint_ids)), float(self._HBWALK_EFFORT_LIMIT), device=self.device
        )
        self._joint_velocity_limits = torch.full(
            (self.num_envs, len(self._joint_ids)), float(self._HBWALK_VELOCITY_LIMIT), device=self.device
        )
        self._joint_armature_targets = torch.full(
            (self.num_envs, len(self._joint_ids)), float(self._HBWALK_ARMATURE), device=self.device
        )
        self._apply_joint_pd_targets_to_sim()
        self._log_startup_summary()

    def _run_onnx_inference(self, policy_input_np: np.ndarray) -> np.ndarray:
        # Some exported hbwalk ONNX models have static batch size 1.
        # In that case, run per-env inference and stitch outputs.
        if self._expected_input_batch == 1 and policy_input_np.shape[0] != 1:
            outputs: list[np.ndarray] = []
            for env_idx in range(policy_input_np.shape[0]):
                single_input = policy_input_np[env_idx : env_idx + 1]
                single_output = self._ort_session.run([self._ort_output_name], {self._ort_input_name: single_input})[0]
                outputs.append(single_output)
            return np.concatenate(outputs, axis=0)
        return self._ort_session.run([self._ort_output_name], {self._ort_input_name: policy_input_np})[0]

    @property
    def action_dim(self) -> int:
        """Lower body command [vx, vy, yaw_rate]."""
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def _load_hbwalk_pd_targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        import yaml

        metadata = self._ort_session.get_modelmeta().custom_metadata_map or {}
        metadata_names_raw = metadata.get("joint_names") or metadata.get("dof_names")
        metadata_joint_names: list[str] = []
        if metadata_names_raw is not None:
            parsed_names = self._parse_metadata_list(metadata_names_raw, "joint_names")
            metadata_joint_names = [str(name) for name in parsed_names]

        def _resolve_metadata_values(metadata_key: str) -> tuple[np.ndarray | None, int]:
            raw = metadata.get(metadata_key)
            if raw is None:
                return None, 0
            parsed_values = self._parse_metadata_list(raw, metadata_key)
            try:
                values = np.array([float(v) for v in parsed_values], dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"ONNX metadata `{metadata_key}` must be numeric list.") from exc

            out = np.full(len(self._HBWALK_ENV_JOINT_NAMES), np.nan, dtype=np.float32)
            if metadata_joint_names:
                if values.shape[0] != len(metadata_joint_names):
                    raise ValueError(
                        f"ONNX metadata `joint_names` and `{metadata_key}` length mismatch: "
                        f"{len(metadata_joint_names)} vs {values.shape[0]}"
                    )
                metadata_index = {}
                for idx, name in enumerate(metadata_joint_names):
                    normalized = self._normalize_joint_name(name)
                    metadata_index[name] = idx
                    metadata_index[normalized] = idx
                applied = 0
                for env_idx, joint_name in enumerate(self._HBWALK_ENV_JOINT_NAMES):
                    resolved_idx = metadata_index.get(joint_name)
                    if resolved_idx is None:
                        resolved_idx = metadata_index.get(self._normalize_joint_name(joint_name))
                    if resolved_idx is None:
                        for src_name, src_idx in metadata_index.items():
                            if src_name.endswith(joint_name):
                                resolved_idx = src_idx
                                break
                    if resolved_idx is None:
                        continue
                    out[env_idx] = values[resolved_idx]
                    applied += 1
                return out, applied

            # Fallback when no joint_names metadata is provided.
            if values.shape[0] == len(self._HBWALK_ENV_JOINT_NAMES):
                return values.copy(), len(self._HBWALK_ENV_JOINT_NAMES)
            if values.shape[0] == len(self._HBWALK_AGENT_JOINT_NAMES):
                env_to_agent = [self._HBWALK_ENV_JOINT_NAMES.index(name) for name in self._HBWALK_AGENT_JOINT_NAMES]
                out[env_to_agent] = values
                return out, len(self._HBWALK_AGENT_JOINT_NAMES)
            return None, 0

        # Load yaml as fallback baseline, but prefer metadata when available.
        self._pd_gain_source = "hbwalk_cfg"
        config_path = retrieve_file_path(self.cfg.hbwalk_cfg_path)
        with open(config_path, encoding="utf-8") as f:
            hbwalk_cfg = yaml.safe_load(f)

        kp = np.array(hbwalk_cfg["kp"], dtype=np.float32)
        kd = np.array(hbwalk_cfg["kd"], dtype=np.float32)
        if kp.shape[0] != len(self._HBWALK_ENV_JOINT_NAMES) or kd.shape[0] != len(self._HBWALK_ENV_JOINT_NAMES):
            raise ValueError(
                "HBWALK kp/kd length mismatch: "
                f"kp={kp.shape[0]}, kd={kd.shape[0]}, expected={len(self._HBWALK_ENV_JOINT_NAMES)}"
            )
        # Track source per env-order joint for detailed startup diagnostics.
        # Source priority: onnx_metadata > yaml > usd_implicit.
        pd_source_env = ["yaml"] * len(self._HBWALK_ENV_JOINT_NAMES)

        kp_meta, kp_applied = _resolve_metadata_values("joint_stiffness")
        kd_meta, kd_applied = _resolve_metadata_values("joint_damping")

        if kp_meta is not None and kp_applied > 0:
            kp_mask = ~np.isnan(kp_meta)
            kp[kp_mask] = kp_meta[kp_mask]
            for idx, is_set in enumerate(kp_mask.tolist()):
                if is_set:
                    pd_source_env[idx] = "onnx_metadata"
        if kd_meta is not None and kd_applied > 0:
            kd_mask = ~np.isnan(kd_meta)
            kd[kd_mask] = kd_meta[kd_mask]
            for idx, is_set in enumerate(kd_mask.tolist()):
                if is_set:
                    pd_source_env[idx] = "onnx_metadata"
        if kp_applied > 0 or kd_applied > 0:
            self._pd_gain_source = f"onnx_metadata_priority(kp={kp_applied},kd={kd_applied})"

        env_to_agent = [self._HBWALK_ENV_JOINT_NAMES.index(name) for name in self._HBWALK_AGENT_JOINT_NAMES]
        # Build full per-controlled-joint PD report in controlled (agent/sim) order.
        self._pd_joint_report = []
        for agent_idx, env_idx in enumerate(env_to_agent):
            source = pd_source_env[env_idx]
            if source not in ("onnx_metadata", "yaml"):
                source = "usd_implicit"
            self._pd_joint_report.append(
                {
                    "joint": self._HBWALK_AGENT_JOINT_NAMES[agent_idx],
                    "kp": float(kp[env_idx]),
                    "kd": float(kd[env_idx]),
                    "source": source,
                }
            )
        kp_agent = torch.tensor(kp[env_to_agent], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        kd_agent = torch.tensor(kd[env_to_agent], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        return kp_agent, kd_agent

    def _log_startup_summary(self):
        print(
            "[TiangongHBWalkAction] startup checks: "
            f"input_dim={self._expected_input_dim}, output_dim={self._expected_output_dim}, "
            f"history={self._history_length}, frame_dim={self._frame_dim}, "
            f"input_batch={self._expected_input_batch}, joints={self._sim_joint_names}"
        )
        print(
            "[TiangongHBWalkAction] kp/kd preview: "
            f"kp={self._joint_stiffness_targets[0, :4].tolist()}, "
            f"kd={self._joint_damping_targets[0, :4].tolist()}, "
            f"source={self._pd_gain_source}"
        )
        print(
            "[TiangongHBWalkAction] limits preview: "
            f"effort={self._joint_effort_limits[0, :2].tolist()}, "
            f"velocity={self._joint_velocity_limits[0, :2].tolist()}, "
            f"armature={self._joint_armature_targets[0, :2].tolist()}"
        )
        print("[TiangongHBWalkAction] kp/kd full joint report:")
        for item in getattr(self, "_pd_joint_report", []):
            print(
                f"  - joint={item['joint']}, kp={item['kp']:.6f}, kd={item['kd']:.6f}, source={item['source']}"
            )

    def _apply_joint_pd_targets_to_sim(self, env_ids: Sequence[int] | slice | None = None):
        if env_ids is None:
            stiffness = self._joint_stiffness_targets
            damping = self._joint_damping_targets
            effort_limits = self._joint_effort_limits
            velocity_limits = self._joint_velocity_limits
            armature = self._joint_armature_targets
        else:
            stiffness = self._joint_stiffness_targets[env_ids]
            damping = self._joint_damping_targets[env_ids]
            effort_limits = self._joint_effort_limits[env_ids]
            velocity_limits = self._joint_velocity_limits[env_ids]
            armature = self._joint_armature_targets[env_ids]
        self._asset.write_joint_stiffness_to_sim(stiffness, joint_ids=self._joint_ids, env_ids=env_ids)
        self._asset.write_joint_damping_to_sim(damping, joint_ids=self._joint_ids, env_ids=env_ids)
        self._asset.write_joint_effort_limit_to_sim(effort_limits, joint_ids=self._joint_ids, env_ids=env_ids)
        self._asset.write_joint_velocity_limit_to_sim(velocity_limits, joint_ids=self._joint_ids, env_ids=env_ids)
        self._asset.write_joint_armature_to_sim(armature, joint_ids=self._joint_ids, env_ids=env_ids)

        if not self._pd_runtime_verify:
            return
        if env_ids is not None and not self._pd_runtime_verify_always:
            return
        if self._pd_runtime_verify_logged and not self._pd_runtime_verify_always:
            return

        try:
            sim_stiffness = self._read_physx_dof_values(self._asset.root_physx_view.get_dof_stiffnesses)
            sim_damping = self._read_physx_dof_values(self._asset.root_physx_view.get_dof_dampings)
        except Exception as exc:
            print(f"[TiangongHBWalkAction] runtime pd verify skipped: {exc}")
            self._pd_runtime_verify_logged = True
            return
        target_stiffness = self._joint_stiffness_targets[0].detach().cpu().tolist()
        target_damping = self._joint_damping_targets[0].detach().cpu().tolist()
        print("[TiangongHBWalkAction] runtime pd verify (env0, after write_joint_*_to_sim):")
        for idx, joint_name in enumerate(self._sim_joint_names):
            source = "unknown"
            if idx < len(getattr(self, "_pd_joint_report", [])):
                source = str(self._pd_joint_report[idx].get("source", "unknown"))
            print(
                "  - joint="
                f"{joint_name}, "
                f"target_kp={target_stiffness[idx]:.6f}, sim_kp={sim_stiffness[idx]:.6f}, "
                f"target_kd={target_damping[idx]:.6f}, sim_kd={sim_damping[idx]:.6f}, "
                f"source={source}"
            )
        self._pd_runtime_verify_logged = True

    def _read_physx_dof_values(self, read_fn) -> list[float]:
        values = read_fn()
        values = self._to_torch(values)
        values = values.to(device=self.device)
        env0_values = values[0] if values.ndim > 1 else values
        joint_ids = torch.as_tensor(self._joint_ids, dtype=torch.long, device=env0_values.device)
        return env0_values.index_select(0, joint_ids).detach().cpu().tolist()

    def _to_torch(self, values) -> torch.Tensor:
        if torch.is_tensor(values):
            return values
        try:
            import warp as wp

            return wp.to_torch(values)
        except Exception:
            return torch.as_tensor(values, device=self.device)

    def _build_hbwalk_frame(self, base_command: torch.Tensor) -> torch.Tensor:
        cmd = base_command[:, :3]
        ang_vel = self._to_torch(self._asset.data.root_ang_vel_b).to(device=self.device)
        gravity = self._to_torch(self._asset.data.projected_gravity_b).to(device=self.device)
        joint_pos = self._to_torch(self._asset.data.joint_pos).to(device=self.device)
        joint_vel = self._to_torch(self._asset.data.joint_vel).to(device=self.device)
        joint_ids = self._joint_ids_tensor.to(device=joint_pos.device)
        joint_pos_rel = joint_pos.index_select(1, joint_ids) - self._policy_output_offset
        joint_vel_rel = joint_vel.index_select(1, joint_ids)
        frame = torch.cat([ang_vel, gravity, cmd, joint_pos_rel, joint_vel_rel, self._last_policy_actions], dim=-1)
        return torch.clamp(frame, min=-self._clip_observation, max=self._clip_observation)

    def process_actions(self, actions: torch.Tensor):
        base_command = actions[:, :3]
        frame = self._build_hbwalk_frame(base_command)
        if self._is_first_obs:
            self._obs_history[:] = frame.unsqueeze(1).repeat(1, self._history_length, 1)
            self._is_first_obs = False
        else:
            self._obs_history = torch.roll(self._obs_history, shifts=-1, dims=1)
            self._obs_history[:, -1, :] = frame

        policy_input = self._obs_history.reshape(self.num_envs, -1)
        if self._expected_input_dim is not None and policy_input.shape[-1] != self._expected_input_dim:
            raise ValueError(
                "ONNX input dimension mismatch after hbwalk-aligned build: "
                f"expected {self._expected_input_dim}, got {policy_input.shape[-1]} "
                f"(history={self._history_length}, frame_dim={self._frame_dim})."
            )

        policy_input_np = policy_input.detach().cpu().numpy().astype(np.float32)
        model_output_np = self._run_onnx_inference(policy_input_np)
        model_output = torch.from_numpy(model_output_np).to(device=self.device, dtype=torch.float32)
        if self._expected_output_dim is not None and model_output.shape[-1] != self._expected_output_dim:
            raise ValueError(
                f"ONNX output dimension mismatch: expected {self._expected_output_dim}, got {model_output.shape[-1]}."
            )
        if model_output.shape[-1] < len(self._joint_ids):
            raise ValueError(f"HBWALK ONNX output dim must be at least {len(self._joint_ids)}, got {model_output.shape[-1]}.")
        clipped_output = torch.clamp(model_output[:, : len(self._joint_ids)], min=-self._clip_action, max=self._clip_action)
        self._last_policy_actions = clipped_output

        self._raw_actions = clipped_output
        self._processed_actions = self._policy_output_offset + self._policy_action_scale * clipped_output

        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        reset_ids: Sequence[int] | slice
        if env_ids is None:
            reset_ids = slice(None)
        else:
            reset_ids = env_ids
        self._obs_history[reset_ids] = 0.0
        self._last_policy_actions[reset_ids] = 0.0
        self._apply_joint_pd_targets_to_sim(env_ids=env_ids)
        self._is_first_obs = True
