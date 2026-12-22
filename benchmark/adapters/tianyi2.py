from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import isaaclab.utils.math as math_utils
import numpy as np
import torch
import warp as wp

from benchmark.configs.tianyi2_collection import TIANYI2_COLLECTION_CONFIG
from benchmark.configs.tianyi2_robot import (
    CAMERA_CONFIGS,
    POSTURE_JOINT_NAMES,
    TIANYI2_ROBOT_CONFIG,
    camera_supersample_factor,
)
from benchmark.utils.camera_downsample import (
    downsample_depth,
    downsample_rgb,
    scale_intrinsic_matrix,
)
from benchmark.utils.camera_pose import compute_external_camera_view
from benchmark.utils.kit_viewport_workspace import sync_external_right_viewport
from isaaclab_arena.terms.transforms import transform_pose_from_world_to_target_frame


class Tianyi2EnvAdapter:
    def __init__(
        self,
        env,
        camera_sensor_names: Sequence[str] | None = None,
        layout_instance_names: Sequence[str] | None = None,
        robot_config: dict[str, Any] | None = None,
    ):
        self.env = env
        self.layout_instance_names = list(layout_instance_names) if layout_instance_names is not None else None
        config = robot_config if robot_config is not None else TIANYI2_ROBOT_CONFIG
        self.left_arm_joints = list(config["l_arm_joint_name"])
        self.right_arm_joints = list(config["r_arm_joint_name"])
        self.left_hand_joints = list(config["l_ee_joint_name"])
        self.right_hand_joints = list(config["r_ee_joint_name"])
        self.robot = env.scene["robot"]
        self.available_camera_sensor_names = [name for name in CAMERA_CONFIGS if self._has_scene_entity(name)]
        camera_candidates = list(camera_sensor_names) if camera_sensor_names is not None else self.available_camera_sensor_names
        self.camera_sensor_names = [
            name for name in camera_candidates if name in CAMERA_CONFIGS and name in self.available_camera_sensor_names
        ]
        self.action_shape = tuple(int(v) for v in env.action_space.shape)
        self.action_dim = int(self.action_shape[-1])
        self.body_names = list(self.robot.data.body_names)
        self.joint_name_to_index = {name: idx for idx, name in enumerate(self.robot.data.joint_names)}
        self.base_body_name = "body_yaw_link"
        self.left_ee_body_name = "left_base_link"
        self.right_ee_body_name = "right_base_link"
        self.posture_joint_ids = [self.joint_name_to_index[name] for name in POSTURE_JOINT_NAMES]
        default_joint_pos = wp.to_torch(self.robot.data.default_joint_pos)
        self.posture_joint_targets = default_joint_pos[:, self.posture_joint_ids].clone().to(dtype=torch.float32)
        self.posture_joint_velocities = torch.zeros_like(self.posture_joint_targets)

    def _has_scene_entity(self, name: str) -> bool:
        try:
            self.env.scene[name]
            return True
        except Exception:
            return False

    def snap_to_configured_pose(self) -> None:
        default_joint_pos = wp.to_torch(self.robot.data.default_joint_pos).clone().to(dtype=torch.float32)
        default_joint_vel = wp.to_torch(self.robot.data.default_joint_vel).clone().to(dtype=torch.float32)
        self.robot.set_joint_position_target_index(target=default_joint_pos)
        self.robot.set_joint_velocity_target_index(target=default_joint_vel)
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)

    def snap_to_command(self, command_dict: dict[str, Any]) -> None:
        joint_pos = wp.to_torch(self.robot.data.default_joint_pos).clone().to(dtype=torch.float32)
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.posture_joint_ids] = self.posture_joint_targets
        command_blocks = (
            (self.left_arm_joints, command_dict["left_arm"]),
            (self.right_arm_joints, command_dict["right_arm"]),
            (self.left_hand_joints, command_dict["left_hand"]),
            (self.right_hand_joints, command_dict["right_hand"]),
        )
        for joint_names, values in command_blocks:
            joint_ids = [self.joint_name_to_index[name] for name in joint_names]
            joint_pos[:, joint_ids] = torch.tensor(values, device=self.env.device, dtype=torch.float32)
        self.robot.set_joint_position_target_index(target=joint_pos)
        self.robot.set_joint_velocity_target_index(target=joint_vel)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel)

    def zero_action(self) -> torch.Tensor:
        return torch.zeros(self.action_shape, device=self.env.device, dtype=torch.float32)

    def build_action_tensor(self, command_dict: dict[str, Any]) -> torch.Tensor:
        action = np.concatenate(
            [
                np.asarray(command_dict["left_arm"], dtype=np.float32),
                np.asarray(command_dict["right_arm"], dtype=np.float32),
                np.asarray(command_dict["left_hand"], dtype=np.float32),
                np.asarray(command_dict["right_hand"], dtype=np.float32),
            ]
        )
        if action.shape[0] != self.action_dim:
            raise ValueError(
                f"Invalid Tianyi2 action length, expected {self.action_dim}, received {action.shape[0]}."
            )
        action_t = torch.tensor(action, device=self.env.device, dtype=torch.float32)
        return action_t.unsqueeze(0).repeat(self.action_shape[0], 1)

    def apply_static_posture_targets(self) -> None:
        self.robot.set_joint_position_target_index(target=self.posture_joint_targets, joint_ids=self.posture_joint_ids)
        self.robot.set_joint_velocity_target_index(target=self.posture_joint_velocities, joint_ids=self.posture_joint_ids)

    def set_collection_posture_targets(self, robot_state: dict[str, Any] | None) -> None:
        if not robot_state:
            return
        posture_joints = robot_state.get("posture_joints")
        if not isinstance(posture_joints, dict):
            return
        for column, joint_name in enumerate(POSTURE_JOINT_NAMES):
            if joint_name in posture_joints:
                self.posture_joint_targets[:, column] = float(posture_joints[joint_name])

    def _get_joint_values(self, joint_names: list[str]) -> torch.Tensor:
        joint_indices = [self.joint_name_to_index[name] for name in joint_names]
        return wp.to_torch(self.robot.data.joint_pos)[:, joint_indices]

    def get_collection_robot_state(self) -> dict[str, Any]:
        posture_joint_values = self._get_joint_values(POSTURE_JOINT_NAMES)[0].detach().cpu().numpy()
        posture_joints = {
            joint_name: float(joint_value)
            for joint_name, joint_value in zip(POSTURE_JOINT_NAMES, posture_joint_values.tolist(), strict=True)
        }
        waist_value = posture_joints.get("waist_pitch_joint", 0.0)
        return {
            "left_arm": self._get_joint_values(self.left_arm_joints)[0].detach().cpu().numpy().astype(float).tolist(),
            "right_arm": self._get_joint_values(self.right_arm_joints)[0].detach().cpu().numpy().astype(float).tolist(),
            "left_hand": self._get_joint_values(self.left_hand_joints)[0].detach().cpu().numpy().astype(float).tolist(),
            "right_hand": self._get_joint_values(self.right_hand_joints)[0].detach().cpu().numpy().astype(float).tolist(),
            "waist": float(waist_value),
            "posture_joints": posture_joints,
        }

    def _pose_matrix_to_xyz_quat(self, pose_matrix: torch.Tensor) -> np.ndarray:
        pos, rot = math_utils.unmake_pose(pose_matrix)
        quat = math_utils.quat_from_matrix(rot)
        return torch.cat([pos, quat], dim=-1)[0].detach().cpu().numpy()

    def configure_external_right_camera(
        self,
        robot_init_position: Sequence[float],
        robot_init_orientation_deg: Sequence[float],
    ) -> None:
        if "camera_external_right" not in self.available_camera_sensor_names:
            return
        view = TIANYI2_COLLECTION_CONFIG["view"]
        right_eye, right_target = compute_external_camera_view(
            view["right_eye"],
            view["right_target"],
            robot_init_position,
            robot_init_orientation_deg,
        )
        sync_external_right_viewport(self.env, right_eye, right_target)

    def get_camera_observations(self) -> dict[str, dict[str, np.ndarray] | int | bool]:
        color_images: dict[str, np.ndarray] = {}
        depth_images: dict[str, np.ndarray] = {}
        for camera_name in self.camera_sensor_names:
            camera = self.env.scene[camera_name]
            factor = camera_supersample_factor(camera_name)
            rgb = camera.data.output["rgb"].torch[0]
            depth = camera.data.output["distance_to_image_plane"].torch[0]
            if rgb.shape[-1] > 3:
                rgb = rgb[..., :3]
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            # 先在 GPU 上降采样再拷回 CPU：2560x1440 的 RGB+depth 每帧约 26MB，
            # 先拷后处理会让 PCIe 带宽吃掉超采样的全部收益。
            rgb = downsample_rgb(rgb, factor)
            depth = downsample_depth(depth, factor)
            rgb_np = rgb.detach().cpu().numpy()
            depth_np = depth.detach().cpu().numpy()
            color_images[camera_name] = rgb_np.astype(np.uint8)
            depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=65.535, neginf=0.0)
            depth_images[camera_name] = (depth_np * 1000.0).astype(np.float32)
        return {
            "color_images": color_images,
            "depth_images": depth_images,
        }

    def build_policy_observation(self, timestamp_ms: int) -> dict[str, Any]:
        camera_observations = self.get_camera_observations()
        return {
            "puppet": self.get_puppet_state(timestamp_ms),
            "camera_observations": {
                "timestamp": timestamp_ms,
                "color_images": camera_observations["color_images"],
                "depth_images": camera_observations["depth_images"],
            },
        }

    def get_camera_static_data(self) -> dict[str, dict[str, Any]]:
        body_link_state_w = wp.to_torch(self.robot.data.body_link_state_w)
        base_pose_w = body_link_state_w[:, self.body_names.index(self.base_body_name), :7]
        static_data = {
            "camera_model": {},
            "camera_color_resolution": {},
            "camera_color_channel": {},
            "camera_depth_resolution": {},
            "camera_intrinsics": {},
            "camera_extrinsics": {},
        }
        for camera_name in self.camera_sensor_names:
            camera = self.env.scene[camera_name]
            config = CAMERA_CONFIGS[camera_name]
            camera_pos_w = camera.data.pos_w.torch
            camera_quat_w = camera.data.quat_w_world.torch
            camera_pos_b, camera_quat_b = math_utils.subtract_frame_transforms(
                base_pose_w[:, :3],
                base_pose_w[:, 3:7],
                camera_pos_w,
                camera_quat_w,
            )
            camera_rot_b = math_utils.matrix_from_quat(camera_quat_b)
            camera_pose_b = math_utils.make_pose(camera_pos_b, camera_rot_b)
            static_data["camera_model"][camera_name] = config["cam_type"]
            static_data["camera_color_resolution"][camera_name] = config["cam_resolution"]
            static_data["camera_color_channel"][camera_name] = "bgr"
            static_data["camera_depth_resolution"][camera_name] = config["cam_resolution"]
            # camera.data.intrinsic_matrices 是**渲染分辨率**下的内参，会随超采样翻倍；
            # 而上面 camera_color_resolution 报的是 config 里的输出分辨率（1280x720）。
            # 不换算的话内参与图像分辨率对不上，下游做投影/点云会全错，且不会报错。
            static_data["camera_intrinsics"][camera_name] = {
                "matrix": scale_intrinsic_matrix(
                    camera.data.intrinsic_matrices.torch[0].detach().cpu().numpy(),
                    camera_supersample_factor(camera_name),
                )
            }
            static_data["camera_extrinsics"][camera_name] = camera_pose_b[0].detach().cpu().numpy()
        return static_data

    def get_puppet_state(self, timestamp_ms: int) -> dict[str, dict[str, Any]]:
        left_pose = transform_pose_from_world_to_target_frame(
            self.env,
            target_link_name=self.left_ee_body_name,
            target_frame_name=self.base_body_name,
        )
        right_pose = transform_pose_from_world_to_target_frame(
            self.env,
            target_link_name=self.right_ee_body_name,
            target_frame_name=self.base_body_name,
        )
        return {
            "arm_left_position_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._get_joint_values(self.left_arm_joints)[0].detach().cpu().numpy(),
            },
            "arm_right_position_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._get_joint_values(self.right_arm_joints)[0].detach().cpu().numpy(),
            },
            "end_effector_left_position_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._get_joint_values(self.left_hand_joints)[0].detach().cpu().numpy(),
            },
            "end_effector_right_position_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._get_joint_values(self.right_hand_joints)[0].detach().cpu().numpy(),
            },
            "end_effector_left_pose_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._pose_matrix_to_xyz_quat(left_pose),
            },
            "end_effector_right_pose_raw": {
                "timestamp": timestamp_ms,
                "is_intervene": False,
                "data": self._pose_matrix_to_xyz_quat(right_pose),
            },
        }

