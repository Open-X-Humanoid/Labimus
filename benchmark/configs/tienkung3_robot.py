from __future__ import annotations

from typing import Any

TIENKUNG3_ROBOT_CONFIG: dict[str, Any] = {
    "usd_path": "assets/robots/tienkung3/usd/tienkung3.usd",
    "urdf_path": "assets/robots/tienkung3/tienkung3_urdf/urdf/tienkung3.urdf",
    "mesh_path": "assets/robots/tienkung3",
    "onnx_model_path": "assets/policies/tienkung3/hbwalk/default.onnx",
    "hbwalk_cfg_path": "assets/policies/tienkung3/hbwalk/hbwalk_lab.yaml",
    "namespace": "/TienKung3",
    "init_position": (-1.83, 0.0, 0.968),
    "init_orientation_deg": (0.0, 0.0, 0.0),
    "init_orientation": (0.7071, 0.0, 0.0, 0.7071),
    "camera_head": {
        "base_link": "/head_pitch_link/camera_head_link",
        "frequency": 30,
        "position": (0.0, 0.0, 0.02),
        "orientation": (0.88701, 0.0, 0.0, 0.46175),
        # "orientation": (0.82904, 0.0, 0.0, 0.55919),
        # "position": (0.08443453827800548, 0.011245316198119023, 0.5977700833173003),
        # "orientation": (0.59623, 0.38015, -0.38015, -0.59623),
        "focal_length": 1.93,
        "camera_matrix": (
            (458.7488, 0.0, 323.3297),
            (0.0, 458.8663, 240.6295),
            (0.0, 0.0, 1.0),
        ),
        "cam_resolution": (640, 480),
        "cam_type": "TienKung3HeadCamera",
    },
    "camera_external_right": {
        "frequency": 30,
        "focal_length": 1.93,
        "camera_matrix": (
            (458.7488, 0.0, 323.3297),
            (0.0, 458.8663, 240.6295),
            (0.0, 0.0, 1.0),
        ),
        "cam_resolution": (640, 480),
        "cam_type": "PinholeExternalRight",
    },
}

LEFT_ARM_JOINTS = [
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
]

RIGHT_ARM_JOINTS = [
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
]

HAND_JOINTS = [
    "left_index_proximal_joint",
    "left_middle_proximal_joint",
    "left_pinky_proximal_joint",
    "left_ring_proximal_joint",
    "left_thumb_metacarpal_joint",
    "right_index_proximal_joint",
    "right_middle_proximal_joint",
    "right_pinky_proximal_joint",
    "right_ring_proximal_joint",
    "right_thumb_metacarpal_joint",
    "left_index_distal_joint",
    "left_middle_distal_joint",
    "left_pinky_distal_joint",
    "left_ring_distal_joint",
    "left_thumb_proximal_joint",
    "right_index_distal_joint",
    "right_middle_distal_joint",
    "right_pinky_distal_joint",
    "right_ring_distal_joint",
    "right_thumb_proximal_joint",
    "left_thumb_distal_joint",
    "right_thumb_distal_joint",
]

LEFT_HAND_JOINTS = [joint for joint in HAND_JOINTS if joint.startswith("left_")]
RIGHT_HAND_JOINTS = [joint for joint in HAND_JOINTS if joint.startswith("right_")]

TIANSUO_LEFT_HAND_KEYS = (
    "left_index_stretch",
    "left_middle_stretch",
    "left_pinky_stretch",
    "left_ring_stretch",
    "left_thumb_spread",
    "left_thumb_stretch",
)
TIANSUO_RIGHT_HAND_KEYS = (
    "right_index_stretch",
    "right_middle_stretch",
    "right_pinky_stretch",
    "right_ring_stretch",
    "right_thumb_spread",
    "right_thumb_stretch",
)

TIANSUO_TO_LEFT_HAND_JOINTS = {
    "left_index_stretch": ("left_index_proximal_joint", "left_index_distal_joint"),
    "left_middle_stretch": ("left_middle_proximal_joint", "left_middle_distal_joint"),
    "left_pinky_stretch": ("left_pinky_proximal_joint", "left_pinky_distal_joint"),
    "left_ring_stretch": ("left_ring_proximal_joint", "left_ring_distal_joint"),
    "left_thumb_spread": ("left_thumb_metacarpal_joint",),
    "left_thumb_stretch": ("left_thumb_proximal_joint", "left_thumb_distal_joint"),
}
TIANSUO_TO_RIGHT_HAND_JOINTS = {
    "right_index_stretch": ("right_index_proximal_joint", "right_index_distal_joint"),
    "right_middle_stretch": ("right_middle_proximal_joint", "right_middle_distal_joint"),
    "right_pinky_stretch": ("right_pinky_proximal_joint", "right_pinky_distal_joint"),
    "right_ring_stretch": ("right_ring_proximal_joint", "right_ring_distal_joint"),
    "right_thumb_spread": ("right_thumb_metacarpal_joint",),
    "right_thumb_stretch": ("right_thumb_proximal_joint", "right_thumb_distal_joint"),
}

LOWER_BODY_JOINTS = [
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
]

WAIST_JOINTS = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

HBWALK_STANDING_JOINT_POS = {
    "hip_pitch_.*": -0.2,
    "hip_roll_.*": 0.0,
    "hip_yaw_.*": 0.0,
    "knee_pitch_.*": 0.42,
    "ankle_pitch_.*": -0.23,
    "ankle_roll_.*": 0.0,
}

ARM_HOME_JOINT_POS = {
    **{joint: 0.0 for joint in LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS},
    "elbow_pitch_l_joint": 0.0, # -1.57
    "elbow_pitch_r_joint": 0.0, # -1.57
}

HAND_HOME_JOINT_POS = {joint: 0.0 for joint in HAND_JOINTS}

CAMERA_CONFIGS = {
    "camera_head": TIENKUNG3_ROBOT_CONFIG["camera_head"],
    "camera_external_right": TIENKUNG3_ROBOT_CONFIG["camera_external_right"],
}
