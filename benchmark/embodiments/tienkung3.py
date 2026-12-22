from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers.pink_ik import PinkIKControllerCfg
from isaaclab.controllers.pink_ik.pink_task_cfg import FrameTaskCfg, NullSpacePostureTaskCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils.configclass import configclass

from benchmark.configs.tienkung3_collection import TIENKUNG3_COLLECTION_CONFIG
from benchmark.configs.tienkung3_robot import (
    ARM_HOME_JOINT_POS,
    CAMERA_CONFIGS,
    HAND_HOME_JOINT_POS,
    HAND_JOINTS,
    HBWALK_STANDING_JOINT_POS,
    LEFT_ARM_JOINTS,
    LOWER_BODY_JOINTS,
    RIGHT_ARM_JOINTS,
    TIENKUNG3_ROBOT_CONFIG,
    WAIST_JOINTS,
)
from benchmark.embodiments.base import ArmMode, EmbodimentBase
from benchmark.locomanipulation.tienkung3.action_cfg import (
    TiangongOnnxLowerBodyActionCfg,
    resolve_default_tienkung_hbwalk_model_path,
)
from benchmark.utils.camera_pose import (
    compute_external_camera_view,
    world_camera_pose_from_view,
)
from benchmark.utils.paths import resolve_benchmark_path
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose

_ROBOT_USD_PATH = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["usd_path"]).as_posix()
_ROBOT_URDF_PATH = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["urdf_path"]).as_posix()
_ROBOT_MESH_PATH = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["mesh_path"]).as_posix()
_HBWALK_CFG_PATH = resolve_benchmark_path(TIENKUNG3_ROBOT_CONFIG["hbwalk_cfg_path"]).as_posix()
_CAMERA_CONFIG = CAMERA_CONFIGS["camera_head"]
_EXTERNAL_RIGHT_CAMERA_CONFIG = CAMERA_CONFIGS["camera_external_right"]
_EXTERNAL_RIGHT_CAMERA_VIEW = TIENKUNG3_COLLECTION_CONFIG["view"]
_EXTERNAL_RIGHT_CAMERA_EYE, _EXTERNAL_RIGHT_CAMERA_TARGET = compute_external_camera_view(
    _EXTERNAL_RIGHT_CAMERA_VIEW["right_eye"],
    _EXTERNAL_RIGHT_CAMERA_VIEW["right_target"],
    TIENKUNG3_ROBOT_CONFIG["init_position"],
    TIENKUNG3_ROBOT_CONFIG["init_orientation_deg"],
)
_EXTERNAL_RIGHT_CAMERA_OFFSET_POS, _EXTERNAL_RIGHT_CAMERA_OFFSET_ROT = world_camera_pose_from_view(
    _EXTERNAL_RIGHT_CAMERA_EYE,
    _EXTERNAL_RIGHT_CAMERA_TARGET,
)
_CAMERA_RESOLUTION = tuple(_CAMERA_CONFIG["cam_resolution"])


def _flatten_intrinsic_matrix(matrix: tuple[tuple[float, float, float], ...]) -> list[float]:
    return [float(value) for row in matrix for value in row]


def _legacy_focal_length_cm(camera_cfg: Mapping[str, Any]) -> float:
    focal_length = float(cast(float, camera_cfg["focal_length"]))
    return focal_length / 10.0


class TienKung3QuestLowerBodyEmbodiment(EmbodimentBase):
    """Benchmark-local TienKung3 embodiment with PinkIK upper body and hbwalk lower body."""

    name = "tienkung3_quest_lower_body"
    default_arm_mode = ArmMode.DUAL_ARM

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        onnx_model_path: str | None = None,
        hbwalk_cfg_path: str | None = None,
    ):
        super().__init__(enable_cameras, initial_pose, concatenate_observation_terms, arm_mode)
        self.scene_config = TienKung3SceneCfg()
        self.action_config = TienKung3LocomanipActionsCfg()
        if onnx_model_path is not None:
            self.action_config.lower_body_joint_pos.onnx_model_path = onnx_model_path
        if hbwalk_cfg_path is not None:
            self.action_config.lower_body_joint_pos.hbwalk_cfg_path = hbwalk_cfg_path
        self.observation_config = TienKung3ObservationsCfg()
        self.observation_config.policy.concatenate_terms = self.concatenate_observation_terms
        self.camera_config = TienKung3CameraCfg()
        self.camera_config.__post_init__()

    def get_teleop_target_frame_prim_path(self) -> str | None:
        return "{ENV_REGEX_NS}/Robot/pelvis"

    def get_command_body_name(self) -> str:
        return "pelvis"


class TienKung3TiensuoLowerBodyEmbodiment(EmbodimentBase):
    """TienKung3 embodiment for TianSuo homomorphic-arm joint teleoperation plus hbwalk lower body."""

    name = "tienkung3_tiensuo_lower_body"
    default_arm_mode = ArmMode.DUAL_ARM

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        onnx_model_path: str | None = None,
        hbwalk_cfg_path: str | None = None,
    ):
        super().__init__(enable_cameras, initial_pose, concatenate_observation_terms, arm_mode)
        self.scene_config = TienKung3SceneCfg()
        self.action_config = TienKung3TiensuoActionsCfg()
        if onnx_model_path is not None:
            self.action_config.lower_body_joint_pos.onnx_model_path = onnx_model_path
        if hbwalk_cfg_path is not None:
            self.action_config.lower_body_joint_pos.hbwalk_cfg_path = hbwalk_cfg_path
        self.observation_config = TienKung3ObservationsCfg()
        self.observation_config.policy.concatenate_terms = self.concatenate_observation_terms
        self.camera_config = TienKung3CameraCfg()
        self.camera_config.__post_init__()

    def get_teleop_target_frame_prim_path(self) -> str | None:
        return "{ENV_REGEX_NS}/Robot/pelvis"

    def get_command_body_name(self) -> str:
        return "pelvis"


@configclass
class TienKung3LocomanipActionsCfg:
    upper_body_ik: PinkInverseKinematicsActionCfg = PinkInverseKinematicsActionCfg(
        pink_controlled_joint_names=RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS,
        hand_joint_names=HAND_JOINTS,
        target_eef_link_names={
            "left_wrist": "wrist_roll_l_link",
            "right_wrist": "wrist_roll_r_link",
        },
        asset_name="robot",
        controller=PinkIKControllerCfg(
            articulation_name="robot",
            base_link_name="pelvis",
            num_hand_joints=len(HAND_JOINTS),
            show_ik_warnings=True,
            urdf_path=_ROBOT_URDF_PATH,
            mesh_path=_ROBOT_MESH_PATH,
            variable_input_tasks=[
                FrameTaskCfg(
                    frame="wrist_roll_l_link",
                    position_cost=1.0,
                    orientation_cost=1.0,
                    lm_damping=10,
                    gain=0.1,
                ),
                FrameTaskCfg(
                    frame="wrist_roll_r_link",
                    position_cost=1.0,
                    orientation_cost=1.0,
                    lm_damping=10,
                    gain=0.1,
                ),
                NullSpacePostureTaskCfg(
                    cost=0.5,
                    lm_damping=1,
                    controlled_frames=["wrist_roll_l_link", "wrist_roll_r_link"],
                    controlled_joints=[
                        "shoulder_pitch_l_joint",
                        "shoulder_roll_l_joint",
                        "shoulder_yaw_l_joint",
                        "shoulder_pitch_r_joint",
                        "shoulder_roll_r_joint",
                        "shoulder_yaw_r_joint",
                        "waist_yaw_joint",
                        "waist_pitch_joint",
                        "waist_roll_joint",
                    ],
                    gain=0.3,
                ),
            ],
            fixed_input_tasks=[],
            xr_enabled=False,
        ),
        enable_gravity_compensation=False,
    )
    lower_body_joint_pos: TiangongOnnxLowerBodyActionCfg = TiangongOnnxLowerBodyActionCfg(
        asset_name="robot",
        preserve_order=True,
        joint_names=LOWER_BODY_JOINTS,
        onnx_model_path=resolve_default_tienkung_hbwalk_model_path() or "",
        obs_history_length=10,
        action_scale=0.25,
        strict_metadata_joint_match=False,
        hbwalk_cfg_path=_HBWALK_CFG_PATH,
    )


@configclass
class TienKung3TiensuoActionsCfg:
    lower_body_joint_pos: TiangongOnnxLowerBodyActionCfg = TiangongOnnxLowerBodyActionCfg(
        asset_name="robot",
        preserve_order=True,
        joint_names=LOWER_BODY_JOINTS,
        onnx_model_path=resolve_default_tienkung_hbwalk_model_path() or "",
        obs_history_length=10,
        action_scale=0.25,
        strict_metadata_joint_match=False,
        hbwalk_cfg_path=_HBWALK_CFG_PATH,
    )


@configclass
class TienKung3SceneCfg:
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_ROBOT_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(TIENKUNG3_ROBOT_CONFIG["init_position"]),
            rot=tuple(TIENKUNG3_ROBOT_CONFIG["init_orientation"]),
            joint_pos={
                **ARM_HOME_JOINT_POS,
                **HAND_HOME_JOINT_POS,
                **HBWALK_STANDING_JOINT_POS,
                **{joint_name: 0.0 for joint_name in WAIST_JOINTS},
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "left_arm": ImplicitActuatorCfg(
                joint_names_expr=LEFT_ARM_JOINTS,
                effort_limit=300.0,
                velocity_limit=100.0,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "right_arm": ImplicitActuatorCfg(
                joint_names_expr=RIGHT_ARM_JOINTS,
                effort_limit=300.0,
                velocity_limit=100.0,
                stiffness=100000.0,
                damping=1000.0,
            ),
            "hands": ImplicitActuatorCfg(
                joint_names_expr=HAND_JOINTS,
                effort_limit=None,
                velocity_limit=None,
                stiffness=None,
                damping=None,
            ),
            "waist": ImplicitActuatorCfg(
                joint_names_expr=WAIST_JOINTS,
                effort_limit=10000.0,
                velocity_limit=2.61,
                stiffness=1000000.0,
                damping=200.0,
            ),
            "legs": ImplicitActuatorCfg(
                joint_names_expr=LOWER_BODY_JOINTS,
                effort_limit=None,
                velocity_limit=None,
                stiffness=None,
                damping=None,
            ),
        },
    )
    waist_imu = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        update_period=0.0,
        offset=ImuCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        debug_vis=False,
    )
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class TienKung3CameraCfg(ArenaCameraCfg):
    camera_head: CameraCfg | None = None
    camera_external_right: CameraCfg | None = None

    def __post_init__(self):
        camera_base_link = str(_CAMERA_CONFIG["base_link"]).strip()
        if not camera_base_link.startswith("/"):
            camera_base_link = f"/{camera_base_link}"
        self.camera_head = CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot{camera_base_link}/camera_head",
            update_period=0.0,
            height=_CAMERA_RESOLUTION[1],
            width=_CAMERA_RESOLUTION[0],
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=_flatten_intrinsic_matrix(_CAMERA_CONFIG["camera_matrix"]),
                width=_CAMERA_RESOLUTION[0],
                height=_CAMERA_RESOLUTION[1],
                clipping_range=(0.01, 10.0),
                focal_length=_legacy_focal_length_cm(_CAMERA_CONFIG),
                lock_camera=True,
            ),
            offset=CameraCfg.OffsetCfg(
                pos=tuple(_CAMERA_CONFIG["position"]),
                rot=tuple(_CAMERA_CONFIG["orientation"]),
                convention="opengl",
            ),
        )
        self.camera_external_right = CameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_external_right",
            update_period=0.0,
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
class TienKung3ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=base_mdp.last_action)
        robot_joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_root_pos = ObsTerm(func=base_mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_root_rot = ObsTerm(func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
