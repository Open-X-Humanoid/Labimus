from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass

from benchmark.configs.tianyi2_collection import TIANYI2_COLLECTION_CONFIG
from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG
from benchmark.configs.tianyi2_robot import (
    LEFT_ARM_JOINTS,
    POSTURE_JOINT_NAMES,
    POSTURE_JOINT_TARGETS,
    RIGHT_ARM_JOINTS,
    TIANYI2_ROBOT_CONFIG,
)
from benchmark.embodiments.base import ArmMode, EmbodimentBase
from benchmark.utils.camera_pose import (
    compute_external_camera_view,
    world_camera_pose_from_view,
)
from benchmark.utils.paths import resolve_benchmark_path
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose

LEFT_HAND_JOINTS = list(TIANYI2_ROBOT_CONFIG["l_ee_joint_name"])
RIGHT_HAND_JOINTS = list(TIANYI2_ROBOT_CONFIG["r_ee_joint_name"])
POSTURE_JOINT_GAINS = dict(TIANYI2_ROBOT_CONFIG["posture_joint_pd_gains"])
LEFT_ARM_HOME = list(TIANYI2_ROBOT_CONFIG["l_arm_home_pose"])
RIGHT_ARM_HOME = list(TIANYI2_ROBOT_CONFIG["r_arm_home_pose"])
_ROBOT_USD_PATH = resolve_benchmark_path(TIANYI2_ROBOT_CONFIG["usd_path"]).as_posix()
_CAMERA_CONFIG = TIANYI2_ROBOT_CONFIG["camera_head"]
_EXTERNAL_RIGHT_CAMERA_CONFIG = TIANYI2_ROBOT_CONFIG["camera_external_right"]
CAMERA_RENDER_RESOLUTION = tuple(_CAMERA_CONFIG["cam_resolution"])
CAMERA_INTRINSIC_RESOLUTION = tuple(_CAMERA_CONFIG.get("intrinsic_resolution", CAMERA_RENDER_RESOLUTION))
# 实际交给 RTX 渲染的分辨率 = 输出分辨率 x 超采样倍数。取图时会降采样回
# CAMERA_RENDER_RESOLUTION 再存盘，所以数据集里的分辨率与真机保持一致。
CAMERA_SUPERSAMPLE = int(_CAMERA_CONFIG.get("supersample", 1))
CAMERA_SUPERSAMPLED_RESOLUTION = (
    CAMERA_RENDER_RESOLUTION[0] * CAMERA_SUPERSAMPLE,
    CAMERA_RENDER_RESOLUTION[1] * CAMERA_SUPERSAMPLE,
)
_EXTERNAL_RIGHT_CAMERA_VIEW = TIANYI2_COLLECTION_CONFIG["view"]
_EXTERNAL_RIGHT_CAMERA_EYE, _EXTERNAL_RIGHT_CAMERA_TARGET = compute_external_camera_view(
    _EXTERNAL_RIGHT_CAMERA_VIEW["right_eye"],
    _EXTERNAL_RIGHT_CAMERA_VIEW["right_target"],
)
_EXTERNAL_RIGHT_CAMERA_OFFSET_POS, _EXTERNAL_RIGHT_CAMERA_OFFSET_ROT = world_camera_pose_from_view(
    _EXTERNAL_RIGHT_CAMERA_EYE,
    _EXTERNAL_RIGHT_CAMERA_TARGET,
)


def _quat_wxyz_to_xyzw(quat_wxyz: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w, x, y, z = quat_wxyz
    return (x, y, z, w)


CAMERA_OFFSET = Pose(
    position_xyz=tuple(_CAMERA_CONFIG["position"]),
    rotation_xyzw=_quat_wxyz_to_xyzw(tuple(_CAMERA_CONFIG["orientation"])),
)


def _flatten_intrinsic_matrix(matrix: tuple[tuple[float, float, float], ...]) -> list[float]:
    return [float(value) for row in matrix for value in row]


def _legacy_focal_length_cm(camera_cfg: Mapping[str, Any]) -> float:
    focal_length = float(cast(float, camera_cfg["focal_length"]))
    return focal_length / 10.0


class Tianyi2Brainco2JointEmbodiment(EmbodimentBase):
    """Benchmark-local TianYi2 BrainCo2 joint-control embodiment."""

    name = "tianyi2_brainco2_joint"
    default_arm_mode = ArmMode.DUAL_ARM
    robot_config: Mapping[str, Any] = TIANYI2_ROBOT_CONFIG

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        camera_offset: Pose | None = CAMERA_OFFSET,
        left_arm_home_pose: list[float] | None = None,
        right_arm_home_pose: list[float] | None = None,
        posture_joint_targets: Mapping[str, float] | None = None,
        apply_home_pose: bool = False,
    ):
        super().__init__(enable_cameras, initial_pose, concatenate_observation_terms, arm_mode)
        self.scene_config = build_tianyi2_scene_cfg(self.robot_config)
        if apply_home_pose:
            self._apply_home_pose(
                left_arm_home_pose=left_arm_home_pose or LEFT_ARM_HOME,
                right_arm_home_pose=right_arm_home_pose or RIGHT_ARM_HOME,
            )
        self._apply_posture_joint_targets(posture_joint_targets or POSTURE_JOINT_TARGETS)
        self.action_config = build_tianyi2_action_cfg(self.robot_config)
        self.observation_config = Tianyi2ObservationsCfg()
        self.observation_config.policy.concatenate_terms = self.concatenate_observation_terms
        self.camera_config = Tianyi2CameraCfg()
        self.camera_config._camera_offset = camera_offset
        self.camera_config.__post_init__()

    def get_teleop_target_frame_prim_path(self) -> str | None:
        return "{ENV_REGEX_NS}/Robot/body_yaw_link"

    def get_command_body_name(self) -> str:
        return "body_yaw_link"

    def _apply_home_pose(self, left_arm_home_pose: list[float], right_arm_home_pose: list[float]) -> None:
        assert self.scene_config is not None
        left_arm_joints = list(self.robot_config["l_arm_joint_name"])
        right_arm_joints = list(self.robot_config["r_arm_joint_name"])
        for joint_name, joint_value in zip(left_arm_joints, left_arm_home_pose, strict=True):
            self.scene_config.robot.init_state.joint_pos[joint_name] = joint_value
        for joint_name, joint_value in zip(right_arm_joints, right_arm_home_pose, strict=True):
            self.scene_config.robot.init_state.joint_pos[joint_name] = joint_value

    def _apply_posture_joint_targets(self, posture_joint_targets: Mapping[str, float]) -> None:
        assert self.scene_config is not None
        for joint_name, joint_value in posture_joint_targets.items():
            self.scene_config.robot.init_state.joint_pos[joint_name] = float(joint_value)


class Tianyi2Revo3JointEmbodiment(Tianyi2Brainco2JointEmbodiment):
    """TianYi2 with BrainCo Revo3 21-DoF hands."""

    name = "tianyi2_revo3_joint"
    robot_config = TIANYI2_REVO3_ROBOT_CONFIG


def build_tianyi2_action_cfg(robot_config: Mapping[str, Any]) -> Tianyi2JointActionCfg:
    cfg = Tianyi2JointActionCfg()
    cfg.left_arm_action.joint_names = list(robot_config["l_arm_joint_name"])
    cfg.right_arm_action.joint_names = list(robot_config["r_arm_joint_name"])
    cfg.left_hand_action.joint_names = list(robot_config["l_ee_joint_name"])
    cfg.right_hand_action.joint_names = list(robot_config["r_ee_joint_name"])
    return cfg


@configclass
class Tianyi2JointActionCfg:
    left_arm_action: JointPositionActionCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEFT_ARM_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )
    right_arm_action: JointPositionActionCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )
    left_hand_action: JointPositionActionCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEFT_HAND_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )
    right_hand_action: JointPositionActionCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=RIGHT_HAND_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


def build_tianyi2_scene_cfg(robot_config: Mapping[str, Any]) -> Tianyi2SceneCfg:
    cfg = Tianyi2SceneCfg()
    left_arm_joints = list(robot_config["l_arm_joint_name"])
    right_arm_joints = list(robot_config["r_arm_joint_name"])
    left_hand_joints = list(robot_config["l_ee_joint_name"])
    right_hand_joints = list(robot_config["r_ee_joint_name"])
    cfg.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=resolve_benchmark_path(robot_config["usd_path"]).as_posix(),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                **{joint_name: 0.0 for joint_name in left_arm_joints},
                **{joint_name: 0.0 for joint_name in right_arm_joints},
                **{joint_name: 0.0 for joint_name in left_hand_joints},
                **{joint_name: 0.0 for joint_name in right_hand_joints},
                **POSTURE_JOINT_TARGETS,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "left_arm": ImplicitActuatorCfg(
                joint_names_expr=left_arm_joints,
                effort_limit=300.0,
                velocity_limit=100.0,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "right_arm": ImplicitActuatorCfg(
                joint_names_expr=right_arm_joints,
                effort_limit=300.0,
                velocity_limit=100.0,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "left_hand": ImplicitActuatorCfg(
                joint_names_expr=left_hand_joints,
                effort_limit=None,
                velocity_limit=None,
                stiffness=None,
                damping=None,
            ),
            "right_hand": ImplicitActuatorCfg(
                joint_names_expr=right_hand_joints,
                effort_limit=None,
                velocity_limit=None,
                stiffness=None,
                damping=None,
            ),
            "posture": ImplicitActuatorCfg(
                joint_names_expr=POSTURE_JOINT_NAMES,
                effort_limit=5000.0,
                velocity_limit=10.0,
                stiffness=float(POSTURE_JOINT_GAINS["stiffness"]),
                damping=float(POSTURE_JOINT_GAINS["damping"]),
            ),
        },
    )
    return cfg


@configclass
class Tianyi2SceneCfg:
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_ROBOT_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                **{joint_name: 0.0 for joint_name in LEFT_ARM_JOINTS},
                **{joint_name: 0.0 for joint_name in RIGHT_ARM_JOINTS},
                **{joint_name: 0.0 for joint_name in LEFT_HAND_JOINTS},
                **{joint_name: 0.0 for joint_name in RIGHT_HAND_JOINTS},
                **POSTURE_JOINT_TARGETS,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "left_arm": ImplicitActuatorCfg(
                joint_names_expr=LEFT_ARM_JOINTS,
                effort_limit_sim=300.0,
                # Preserve the USD arm speed limits (180 deg/s). The legacy
                # velocity_limit=100 was ignored by implicit actuators; moving
                # it to velocity_limit_sim enabled an unintended 100 rad/s.
                velocity_limit_sim=None,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "right_arm": ImplicitActuatorCfg(
                joint_names_expr=RIGHT_ARM_JOINTS,
                effort_limit_sim=300.0,
                velocity_limit_sim=None,  # Inherit authored USD speed limits.
                stiffness=100000.0,
                damping=1000.0,
            ),
            "left_hand": ImplicitActuatorCfg(
                joint_names_expr=LEFT_HAND_JOINTS,
                # None inherits the authored per-joint limits, including the
                # distinct thumb torques. It does not leave the hand unconfigured.
                effort_limit_sim=None,
                velocity_limit_sim=None,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "right_hand": ImplicitActuatorCfg(
                joint_names_expr=RIGHT_HAND_JOINTS,
                effort_limit_sim=None,
                velocity_limit_sim=None,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "posture": ImplicitActuatorCfg(
                joint_names_expr=POSTURE_JOINT_NAMES,
                effort_limit_sim=5000.0,
                # The old velocity_limit=10 was ignored. Keep the effective USD
                # limits instead of enabling a new 10 rad/s solver override.
                velocity_limit_sim=None,
                stiffness=float(POSTURE_JOINT_GAINS["stiffness"]),
                damping=float(POSTURE_JOINT_GAINS["damping"]),
            ),
        },
    )


@configclass
class Tianyi2CameraCfg(ArenaCameraCfg):
    camera_head: CameraCfg | None = None
    camera_external_right: CameraCfg | None = None

    def __post_init__(self):
        camera_offset = getattr(self, "_camera_offset", CAMERA_OFFSET)
        head_camera_spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=_flatten_intrinsic_matrix(_CAMERA_CONFIG["camera_matrix"]),
            width=CAMERA_INTRINSIC_RESOLUTION[0],
            height=CAMERA_INTRINSIC_RESOLUTION[1],
            clipping_range=(0.01, 10.0),
            focal_length=_legacy_focal_length_cm(_CAMERA_CONFIG),
            lock_camera=True,
        )
        assert head_camera_spawn.vertical_aperture is not None
        head_camera_spawn.horizontal_aperture = (
            head_camera_spawn.vertical_aperture * CAMERA_RENDER_RESOLUTION[0] / CAMERA_RENDER_RESOLUTION[1]
        )
        self.camera_head = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/head_roll_link/cam_head",
            # 0.0 表示每个物理步都从 RTX annotator 拉一次相机数据，但采集循环每
            # aligned_stride=4 步（33.3ms 仿真时间）才取一次图 —— 3/4 是白拉的。
            # 实测改成 30ms 后吞吐从 20.6 提到 32.1 步/s。取 0.03 而不是精确的
            # 1/30 是为了避开相位边界：若两者恰好相等，可能偶尔取到上一帧旧数据。
            update_period=0.03,
            height=CAMERA_SUPERSAMPLED_RESOLUTION[1],
            width=CAMERA_SUPERSAMPLED_RESOLUTION[0],
            data_types=["rgb", "distance_to_image_plane"],
            spawn=head_camera_spawn,
            offset=CameraCfg.OffsetCfg(
                pos=camera_offset.position_xyz,
                rot=camera_offset.rotation_xyzw,
                convention="opengl",
            ),
        )
        self.camera_external_right = CameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_external_right",
            # camera_head 那条注释里的 0.0->0.03 修复只改了 camera_head 一路，
            # 这路外部相机被漏改了，导致它仍然每个物理步都从 RTX annotator 拉
            # 一次数据，白白吃掉了 camera_head 那边省出来的吞吐。这路相机的
            # 传感器输出实际上无人消费：tianyi2_zmq_collect.py 和
            # tienkung3_tiansuo_zmq_collect.py 里传给 adapter 的
            # camera_sensor_names 都只有 "camera_head"；操作员看到的 kit
            # viewport 画面走的是独立的渲染通道，不经过这个 sensor 的取图；
            # configure_external_right_camera() 只写这台相机的位姿，从不读它
            # 的图像数据。既然没有任何路径会读取这路相机在物理步之间的中间帧，
            # 降到跟 camera_head 一致的 30Hz 是纯收益，不会丢失任何被消费的数据。
            update_period=0.03,
            height=_EXTERNAL_RIGHT_CAMERA_CONFIG["cam_resolution"][1],
            width=_EXTERNAL_RIGHT_CAMERA_CONFIG["cam_resolution"][0],
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=_flatten_intrinsic_matrix(_EXTERNAL_RIGHT_CAMERA_CONFIG["camera_matrix"]),
                width=_EXTERNAL_RIGHT_CAMERA_CONFIG["cam_resolution"][0],
                height=_EXTERNAL_RIGHT_CAMERA_CONFIG["cam_resolution"][1],
                clipping_range=(0.01, 10.0),
                focal_length=_legacy_focal_length_cm(_EXTERNAL_RIGHT_CAMERA_CONFIG),
                lock_camera=False,
            ),
            offset=CameraCfg.OffsetCfg(
                pos=_EXTERNAL_RIGHT_CAMERA_OFFSET_POS,
                rot=_EXTERNAL_RIGHT_CAMERA_OFFSET_ROT,
                convention="world",
            ),
        )


@configclass
class Tianyi2ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        robot_joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
