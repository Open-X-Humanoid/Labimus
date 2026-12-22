from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from isaaclab.envs.common import ViewerCfg
from scipy.spatial.transform import Rotation as R

from benchmark.core.task_base import TaskBase


class Tianyi2DataCollectionTask(TaskBase):
    """Minimal Arena task for long-running TianYi2 teleoperation collection."""

    def __init__(
        self,
        left_eye: tuple[float, float, float],
        left_target: tuple[float, float, float],
        robot_init_position: tuple[float, float, float],
        robot_init_orientation_deg: tuple[float, float, float],
        tianyi2_task_name: str | None = None,
        tianyi2_task_description: str | None = None,
        tianyi2_task_params: dict | None = None,
        l_arm_init_pose: Sequence[float] | None = None,
        r_arm_init_pose: Sequence[float] | None = None,
        l_arm_home_pose: Sequence[float] | None = None,
        r_arm_home_pose: Sequence[float] | None = None,
        episode_length_s: float = 1.0e9,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=tianyi2_task_description or "TianYi2 teleoperation data collection",
        )
        self.left_eye = np.asarray(left_eye, dtype=float)
        self.left_target = np.asarray(left_target, dtype=float)
        self.robot_init_position = np.asarray(robot_init_position, dtype=float)
        self.robot_init_orientation_deg = np.asarray(robot_init_orientation_deg, dtype=float)
        self.tianyi2_task_name = tianyi2_task_name
        self.tianyi2_task_description = tianyi2_task_description
        self.tianyi2_task_params = tianyi2_task_params or {}
        self.l_arm_init_pose = l_arm_init_pose
        self.r_arm_init_pose = r_arm_init_pose
        self.l_arm_home_pose = l_arm_home_pose
        self.r_arm_home_pose = r_arm_home_pose

    def get_scene_cfg(self):
        return None

    def get_termination_cfg(self):
        return None

    def get_events_cfg(self):
        return None

    def get_mimic_env_cfg(self, arm_mode):
        return None

    def get_metrics(self):
        return []

    def get_viewer_cfg(self) -> ViewerCfg:
        rotation = R.from_euler("xyz", self.robot_init_orientation_deg, degrees=True).as_matrix()
        eye = rotation @ self.left_eye + self.robot_init_position
        lookat = rotation @ self.left_target + self.robot_init_position
        return ViewerCfg(
            eye=(float(eye[0]), float(eye[1]), float(eye[2])),
            lookat=(float(lookat[0]), float(lookat[1]), float(lookat[2])),
        )

