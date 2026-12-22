import numpy as np
import torch
from dataclasses import dataclass

import carb
import carb.input
import omni
import omni.usd
from pxr import Usd, UsdGeom

import isaaclab.utils.math as PoseUtils
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg

from benchmark.teleop.tienkung3_retargeter import TienKung3Retargeter, TienKung3RetargeterCfg


@dataclass
class TienKung3GamepadLocomanipulationRetargeterCfg(RetargeterCfg):
    """TienKung3 VR upper-body retargeter with gamepad lower-body commands."""

    enable_visualization: bool = False
    num_open_xr_hand_joints: int = 52
    hand_joint_names: list[str] | None = None
    v_x_sensitivity: float = 1.0
    v_y_sensitivity: float = 1.0
    yaw_sensitivity: float = 1.0
    dead_zone: float = 0.1
    toggle_button: str = "X"
    pelvis_prim_path: str = "/World/envs/env_0/Robot/pelvis"


class TienKung3GamepadLocomanipulationRetargeter(RetargeterBase):
    """Freeze VR upper body and enable gamepad lower-body commands with a toggle button."""

    def __init__(self, cfg: TienKung3GamepadLocomanipulationRetargeterCfg):
        super().__init__(cfg)
        self.cfg = cfg
        self._upper_body_retargeter = TienKung3Retargeter(
            TienKung3RetargeterCfg(
                sim_device=cfg.sim_device,
                enable_visualization=cfg.enable_visualization,
                num_open_xr_hand_joints=cfg.num_open_xr_hand_joints,
                hand_joint_names=cfg.hand_joint_names,
            )
        )
        self._enabled = False
        self._toggle_pressed = False
        self._frozen_upper_body_action: torch.Tensor | None = None
        self._locked_wrist_targets_in_pelvis: tuple[torch.Tensor, torch.Tensor] | None = None
        self._vr_recenter_wrist_targets: tuple[torch.Tensor, torch.Tensor] | None = None
        self._needs_vr_recenter = False
        self._warned_missing_pelvis = False
        self._base_command_raw = np.zeros((2, 3), dtype=np.float32)
        self._gamepad = None
        self._gamepad_sub = None

        carb.settings.get_settings().set_bool("/persistent/app/omniverse/gamepadCameraControl", False)
        self._carb_input = carb.input
        self._input = carb.input.acquire_input_interface()
        self._appwindow = omni.appwindow.get_default_app_window()
        self._gamepad = self._appwindow.get_gamepad(0)
        if self._gamepad is None:
            print("[TienKung3GamepadLocomanipulation] No gamepad detected. Lower body stays still.")
            return

        gamepad_name = self._input.get_gamepad_name(self._gamepad)
        print(f"[TienKung3GamepadLocomanipulation] Connected to gamepad: {gamepad_name}")
        self._toggle_input = getattr(self._carb_input.GamepadInput, cfg.toggle_button, None)
        if self._toggle_input is None:
            raise ValueError(f"Unsupported gamepad toggle button: {cfg.toggle_button}")
        self._gamepad_sub = self._input.subscribe_to_gamepad_events(self._gamepad, self._on_gamepad_event)

    def __del__(self):
        if getattr(self, "_gamepad_sub", None) is not None and getattr(self, "_gamepad", None) is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._gamepad_sub)
            self._gamepad_sub = None

    def retarget(self, data: dict) -> torch.Tensor:
        upper_body_action = self._upper_body_retargeter.retarget(data)
        if self._enabled:
            upper_body_action = self._apply_pelvis_relative_vr_mapping(upper_body_action)
            if self._frozen_upper_body_action is None:
                self._frozen_upper_body_action = upper_body_action.detach().clone()
                self._locked_wrist_targets_in_pelvis = self._compute_wrist_targets_in_pelvis(self._frozen_upper_body_action)
            upper_body_action = self._frozen_upper_body_action
            lower_body_command = torch.tensor(
                self._resolve_command_buffer(self._base_command_raw), dtype=torch.float32, device=self.cfg.sim_device
            )
        else:
            self._frozen_upper_body_action = None
            if self._needs_vr_recenter:
                self._recenter_vr_mapping(upper_body_action)
            upper_body_action = self._apply_pelvis_relative_vr_mapping(upper_body_action)
            lower_body_command = torch.zeros(3, dtype=torch.float32, device=self.cfg.sim_device)

        return torch.cat([upper_body_action, lower_body_command], dim=-1)

    def _on_gamepad_event(self, event, *args, **kwargs):
        del args, kwargs
        value = float(event.value)
        if abs(value) < self.cfg.dead_zone:
            value = 0.0

        if event.input == self._toggle_input:
            if value > 0.5 and not self._toggle_pressed:
                self._enabled = not self._enabled
                if not self._enabled:
                    self._frozen_upper_body_action = None
                    self._base_command_raw.fill(0.0)
                    self._needs_vr_recenter = True
                print(
                    "[TienKung3GamepadLocomanipulation] "
                    f"gamepad_lower_body_enabled={self._enabled}, upper_body_frozen={self._enabled}"
                )
                self._toggle_pressed = True
            elif value <= 0.5:
                self._toggle_pressed = False

        if event.input in self._input_stick_value_mapping:
            direction, axis, scale = self._input_stick_value_mapping[event.input]
            self._base_command_raw[direction, axis] = scale * value
        return True

    @property
    def _input_stick_value_mapping(self):
        return {
            self._carb_input.GamepadInput.LEFT_STICK_UP: (0, 0, self.cfg.v_x_sensitivity),
            self._carb_input.GamepadInput.LEFT_STICK_DOWN: (1, 0, self.cfg.v_x_sensitivity),
            self._carb_input.GamepadInput.LEFT_STICK_RIGHT: (0, 1, self.cfg.v_y_sensitivity),
            self._carb_input.GamepadInput.LEFT_STICK_LEFT: (1, 1, self.cfg.v_y_sensitivity),
            self._carb_input.GamepadInput.RIGHT_STICK_RIGHT: (0, 2, self.cfg.yaw_sensitivity),
            self._carb_input.GamepadInput.RIGHT_STICK_LEFT: (1, 2, self.cfg.yaw_sensitivity),
        }

    @staticmethod
    def _resolve_command_buffer(raw_command: np.ndarray) -> np.ndarray:
        command_sign = raw_command[1, :] > raw_command[0, :]
        command = raw_command.max(axis=0)
        command[command_sign] *= -1
        return command

    def _compute_wrist_targets_in_pelvis(self, upper_body_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        pelvis_pose = self._get_pelvis_pose_w()
        if pelvis_pose is None:
            return None

        pelvis_inv = PoseUtils.pose_inv(pelvis_pose)
        left_wrist_w = self._pose_from_action(upper_body_action, 0)
        right_wrist_w = self._pose_from_action(upper_body_action, 7)
        return (
            PoseUtils.pose_in_A_to_pose_in_B(left_wrist_w, pelvis_inv).detach().clone(),
            PoseUtils.pose_in_A_to_pose_in_B(right_wrist_w, pelvis_inv).detach().clone(),
        )

    def _recenter_vr_mapping(self, upper_body_action: torch.Tensor) -> None:
        if self._locked_wrist_targets_in_pelvis is None:
            self._locked_wrist_targets_in_pelvis = self._compute_wrist_targets_in_pelvis(upper_body_action)
        if self._locked_wrist_targets_in_pelvis is None:
            return

        self._vr_recenter_wrist_targets = (
            self._pose_from_action(upper_body_action, 0).detach().clone(),
            self._pose_from_action(upper_body_action, 7).detach().clone(),
        )
        self._needs_vr_recenter = False

    def _apply_pelvis_relative_vr_mapping(self, upper_body_action: torch.Tensor) -> torch.Tensor:
        if self._vr_recenter_wrist_targets is None or self._locked_wrist_targets_in_pelvis is None:
            return upper_body_action

        pelvis_pose = self._get_pelvis_pose_w()
        if pelvis_pose is None:
            return upper_body_action

        left_target_w = self._map_wrist_target_to_current_pelvis(
            current_vr_target_w=self._pose_from_action(upper_body_action, 0),
            recenter_vr_target_w=self._vr_recenter_wrist_targets[0],
            recenter_target_in_pelvis=self._locked_wrist_targets_in_pelvis[0],
            pelvis_pose_w=pelvis_pose,
        )
        right_target_w = self._map_wrist_target_to_current_pelvis(
            current_vr_target_w=self._pose_from_action(upper_body_action, 7),
            recenter_vr_target_w=self._vr_recenter_wrist_targets[1],
            recenter_target_in_pelvis=self._locked_wrist_targets_in_pelvis[1],
            pelvis_pose_w=pelvis_pose,
        )

        mapped_action = upper_body_action.clone()
        self._write_pose_to_action(mapped_action, 0, left_target_w)
        self._write_pose_to_action(mapped_action, 7, right_target_w)
        return mapped_action

    def _map_wrist_target_to_current_pelvis(
        self,
        current_vr_target_w: torch.Tensor,
        recenter_vr_target_w: torch.Tensor,
        recenter_target_in_pelvis: torch.Tensor,
        pelvis_pose_w: torch.Tensor,
    ) -> torch.Tensor:
        vr_delta = PoseUtils.pose_in_A_to_pose_in_B(current_vr_target_w, PoseUtils.pose_inv(recenter_vr_target_w))
        target_in_pelvis = PoseUtils.pose_in_A_to_pose_in_B(vr_delta, recenter_target_in_pelvis)
        return PoseUtils.pose_in_A_to_pose_in_B(target_in_pelvis, pelvis_pose_w)

    def _pose_from_action(self, action: torch.Tensor, offset: int) -> torch.Tensor:
        pos = action[offset : offset + 3].unsqueeze(0)
        quat = action[offset + 3 : offset + 7].unsqueeze(0)
        return PoseUtils.make_pose(pos, PoseUtils.matrix_from_quat(quat))[0]

    def _write_pose_to_action(self, action: torch.Tensor, offset: int, pose: torch.Tensor) -> None:
        pos, rot = PoseUtils.unmake_pose(pose.unsqueeze(0))
        action[offset : offset + 3] = pos[0]
        action[offset + 3 : offset + 7] = PoseUtils.quat_from_matrix(rot)[0]

    def _get_pelvis_pose_w(self) -> torch.Tensor | None:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None

        prim = stage.GetPrimAtPath(self.cfg.pelvis_prim_path)
        if not prim.IsValid():
            if not self._warned_missing_pelvis:
                print(
                    "[TienKung3GamepadLocomanipulation] "
                    f"Pelvis prim not found at {self.cfg.pelvis_prim_path}. VR recenter is disabled."
                )
                self._warned_missing_pelvis = True
            return None

        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        translation = transform.ExtractTranslation()
        rotation = transform.ExtractRotationQuat()
        imaginary = rotation.GetImaginary()
        pos = torch.tensor([[translation[0], translation[1], translation[2]]], dtype=torch.float32, device=self.cfg.sim_device)
        quat = torch.tensor(
            [[rotation.GetReal(), imaginary[0], imaginary[1], imaginary[2]]],
            dtype=torch.float32,
            device=self.cfg.sim_device,
        )
        return PoseUtils.make_pose(pos, PoseUtils.matrix_from_quat(quat))[0]


TienKung3GamepadLocomanipulationRetargeterCfg.retargeter_type = TienKung3GamepadLocomanipulationRetargeter
