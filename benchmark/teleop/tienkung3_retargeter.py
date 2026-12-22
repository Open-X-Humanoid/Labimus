# Copyright (c) 2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import numpy as np
import torch
from dataclasses import dataclass

import isaaclab.sim as sim_utils
import isaaclab.utils.math as PoseUtils
from isaaclab.devices import OpenXRDevice
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

# This import exception is suppressed because gr1_t2_dex_retargeting_utils depends on pinocchio which is not available on windows
with contextlib.suppress(Exception):
    from benchmark.teleop.tienkung3_dex_retargeting_utils import TienKung3DexRetargeting

@dataclass
class TienKung3RetargeterCfg(RetargeterCfg):
    """Configuration for the Tienkung3 retargeter."""

    enable_visualization: bool = False
    num_open_xr_hand_joints: int = 52
    hand_joint_names: list[str] | None = None  # List of robot hand joint names

class TienKung3Retargeter(RetargeterBase):
    """Retargets OpenXR hand tracking data to Tienkung3 hand end-effector commands.

    This retargeter maps hand tracking data from OpenXR to joint commands for the TienKung3 robot's hands.
    It handles both left and right hands, converting poses of the hands in OpenXR format joint angles for the TienKung3 robot's hands.
    """
    # Calibration offsets in world frame.
    # NOTE:
    # - These values are for the current setup where robot/world origin is around pelvis height.
    # - Historical configs used larger z offsets when origin was near the ground.
    _LEFT_WRIST_CALIBRATE_POS = (0.0, -0.04, 0.0)
    _RIGHT_WRIST_CALIBRATE_POS = (0.0, -0.07, 0.0)

    def __init__(
        self,
        cfg: TienKung3RetargeterCfg
    ):
        """Initialize the TienKung3 hand retargeter.

        Args:
            enable_visualization: If True, visualize tracked hand joints
            num_open_xr_hand_joints: Number of joints tracked by OpenXR
            device: PyTorch device for computations
            hand_joint_names: List of robot hand joint names
        """

        self._hand_joint_names = cfg.hand_joint_names
        self._hands_controller = TienKung3DexRetargeting(self._hand_joint_names)

        # Initialize visualization if enabled
        self._enable_visualization = cfg.enable_visualization
        self._num_open_xr_hand_joints = cfg.num_open_xr_hand_joints
        self._device = cfg.sim_device
        if self._enable_visualization:
            marker_cfg = VisualizationMarkersCfg(
                prim_path="/Visuals/markers",
                markers={
                    "joint": sim_utils.SphereCfg(
                        radius=0.005,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                    ),
                },
            )
            self._markers = VisualizationMarkers(marker_cfg)

    def retarget(self, data: dict) -> torch.Tensor:
        """Convert hand joint poses to robot end-effector commands.

        Args:
            data: Dictionary mapping tracking targets to joint data dictionaries.

        Returns:
            tuple containing:
                Left wrist pose
                Right wrist pose in USD frame
                Retargeted hand joint angles
        """

        # Access the left and right hand data using the enum key
        left_hand_poses = data[OpenXRDevice.TrackingTarget.HAND_LEFT]
        right_hand_poses = data[OpenXRDevice.TrackingTarget.HAND_RIGHT]

        left_wrist = left_hand_poses.get("wrist")
        right_wrist = right_hand_poses.get("wrist")

        if self._enable_visualization:
            joints_position = np.zeros((self._num_open_xr_hand_joints, 3))

            joints_position[::2] = np.array([pose[:3] for pose in left_hand_poses.values()])
            joints_position[1::2] = np.array([pose[:3] for pose in right_hand_poses.values()])

            self._markers.visualize(translations=torch.tensor(joints_position, device=self._device))

        # Create array of zeros with length matching number of joint names
        left_hand_pos = self._hands_controller.compute_left(left_hand_poses)
        indexes = [self._hand_joint_names.index(name) for name in self._hands_controller.get_left_joint_names()]
        left_retargeted_hand_joints = np.zeros(len(self._hands_controller.get_joint_names()))
        left_retargeted_hand_joints[indexes] = left_hand_pos
        left_hand_joints = left_retargeted_hand_joints

        right_hand_pos = self._hands_controller.compute_right(right_hand_poses)
        indexes = [self._hand_joint_names.index(name) for name in self._hands_controller.get_right_joint_names()]
        right_retargeted_hand_joints = np.zeros(len(self._hands_controller.get_joint_names()))
        right_retargeted_hand_joints[indexes] = right_hand_pos
        right_hand_joints = right_retargeted_hand_joints
        retargeted_hand_joints = left_hand_joints + right_hand_joints
        
        #retargeted_hand_joints[4] = -1 * retargeted_hand_joints[4]
        #retargeted_hand_joints[19] = -1 * retargeted_hand_joints[19]
        #print("-----------------")
        #print(retargeted_hand_joints)

        #debug
        #retargeted_hand_joints = np.zeros(22)

        return torch.cat(
            [
                self._retarget_abs_left(left_wrist),
                self._retarget_abs(right_wrist),
                torch.tensor(retargeted_hand_joints, dtype=torch.float32, device=self._device),
            ]
        )

    def _retarget_abs_left(self, wrist: np.ndarray) -> np.ndarray:
        wrist_pos = torch.tensor(wrist[:3], dtype=torch.float32, device=self._device)
        wrist_quat = torch.tensor(wrist[3:], dtype=torch.float32, device=self._device)
        calibrate_pos = torch.tensor(self._LEFT_WRIST_CALIBRATE_POS, dtype=torch.float32, device=self._device)

        return torch.cat([wrist_pos + calibrate_pos, wrist_quat])
        # return torch.cat([wrist_pos + calibrate_pos + calibrate_pos, wrist_quat])

    def _retarget_abs(self, wrist: np.ndarray) -> np.ndarray:
        """Handle absolute pose retargeting.

        Args:
            wrist: Wrist pose data from OpenXR

        Returns:
            Retargeted wrist pose in USD control frame
        """

        # Convert wrist data in openxr frame to usd control frame

        # Create pose object for openxr_right_wrist_in_world
        # Note: The pose utils require torch tensors
        wrist_pos = torch.tensor(wrist[:3], dtype=torch.float32, device=self._device)
        wrist_quat = torch.tensor(wrist[3:], dtype=torch.float32, device=self._device)
        calibrate_pos = torch.tensor(self._RIGHT_WRIST_CALIBRATE_POS, dtype=torch.float32, device=self._device)
        openxr_right_wrist_in_world = PoseUtils.make_pose(wrist_pos, PoseUtils.matrix_from_quat(wrist_quat))

        # The usd control frame is 180 degrees rotated around z axis wrt to the openxr frame
        # This was determined through trial and error
        zero_pos = torch.zeros(3, dtype=torch.float32, device=self._device)
        # 180 degree rotation around z axis
        z_axis_rot_quat = torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=self._device)
        usd_right_roll_link_in_openxr_right_wrist = PoseUtils.make_pose(
            zero_pos, PoseUtils.matrix_from_quat(z_axis_rot_quat)
        )

        # Convert wrist pose in openxr frame to usd control frame
        usd_right_roll_link_in_world = PoseUtils.pose_in_A_to_pose_in_B(
            usd_right_roll_link_in_openxr_right_wrist, openxr_right_wrist_in_world
        )

        # extract position and rotation
        usd_right_roll_link_in_world_pos, usd_right_roll_link_in_world_mat = PoseUtils.unmake_pose(
            usd_right_roll_link_in_world
        )
        usd_right_roll_link_in_world_quat = PoseUtils.quat_from_matrix(usd_right_roll_link_in_world_mat)

        return torch.cat([usd_right_roll_link_in_world_pos + calibrate_pos, usd_right_roll_link_in_world_quat])


TienKung3RetargeterCfg.retargeter_type = TienKung3Retargeter
