from __future__ import annotations

import math
from typing import Any


TIANYI2_ROBOT_CONFIG: dict[str, Any] = {
    "usd_path": "assets/usds/tianyi_2_6d_force_brainco2_hand_v1/tianyi_2_6d_force_brainco2_hand_v1_pitch_17.usd",
    "namespace": "/TianYi2",
    "init_position": (0.0, 0.0, 0.0),
    "init_orientation_deg": (0.0, 0.0, 0.0),
    "l_arm_home_pose": (
        0.259524,
        0.11028481,
        0.2403924,
        -1.735622,
        -1.4694061,
        -0.33732894,
        0.01364803,
    ),
    "r_arm_home_pose": (
        0.33150613,
        -0.27020207,
        0.14799793,
        -1.7323436,
        1.2002013,
        0.3551929,
        -0.2500993,
    ),
    "art_prim": "/base",
    "arm_type": "dual",
    "l_arm_joint_name": (
        "L_joint_0",
        "L_joint_1",
        "L_joint_2",
        "L_joint_3",
        "L_joint_4",
        "L_joint_5",
        "L_joint_6",
    ),
    "r_arm_joint_name": (
        "R_joint_0",
        "R_joint_1",
        "R_joint_2",
        "R_joint_3",
        "R_joint_4",
        "R_joint_5",
        "R_joint_6",
    ),
    "l_ee_joint_name": (
        "left_thumb_metacarpal_joint",
        "left_thumb_proximal_joint",
        "left_index_proximal_joint",
        "left_middle_proximal_joint",
        "left_ring_proximal_joint",
        "left_pinky_proximal_joint",
    ),
    "r_ee_joint_name": (
        "right_thumb_metacarpal_joint",
        "right_thumb_proximal_joint",
        "right_index_proximal_joint",
        "right_middle_proximal_joint",
        "right_ring_proximal_joint",
        "right_pinky_proximal_joint",
    ),
    "posture_joint_targets_rad": {
        "first_leg_pitch_joint": math.radians(35.0),
        "second_leg_pitch_joint": math.radians(-70.0),
        "waist_pitch_joint": math.radians(35.0),
        "head_pitch_joint": math.radians(17.0),
    },
    "posture_joint_pd_gains": {
        "stiffness": 1000000.0,
        "damping": 100000.0,
    },
    "camera_head": {
        "base_link": "/head_roll_link/cam_head",
        "frequency": 30,
        "position": (0.0831, 0.0, 0.07262),
        "orientation": (0.59623, 0.38015, -0.38015, -0.59623),
        "focal_length": 1.93,
        "camera_matrix": (
            (458.7488, 0.0, 323.3297),
            (0.0, 458.8663, 240.6295),
            (0.0, 0.0, 1.0),
        ),
        "cam_resolution": (1280, 720),
        "intrinsic_resolution": (640, 480),
        "cam_type": "Orbbec_Gemini336",
        # 以 2 倍分辨率渲染再降采样回 cam_resolution 存盘：天平数显笔画只有 1.45mm，
        # 在 1280x720 下仅占 1.73 像素，光追单采样估不准覆盖率、数字整块消失。
        # 2 倍超采样时笔画有 3.46 像素，降采样（面积平均）后数字清晰可读。
        # 实测 4 倍与 2 倍无画质差别但吞吐掉到 1/3，所以固定为 2。
        "supersample": 2,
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
        # 这路相机目前不进数据集（tianyi2_zmq_collect.py 里 camera_sensor_names
        # 只有 camera_head），只给操作员看视口，不需要超采样。
        "supersample": 1,
    },
}

LEFT_ARM_JOINTS = list(TIANYI2_ROBOT_CONFIG["l_arm_joint_name"])
RIGHT_ARM_JOINTS = list(TIANYI2_ROBOT_CONFIG["r_arm_joint_name"])
LEFT_HAND_JOINTS = list(TIANYI2_ROBOT_CONFIG["l_ee_joint_name"])
RIGHT_HAND_JOINTS = list(TIANYI2_ROBOT_CONFIG["r_ee_joint_name"])
POSTURE_JOINT_TARGETS = dict(TIANYI2_ROBOT_CONFIG["posture_joint_targets_rad"])
POSTURE_JOINT_NAMES = list(POSTURE_JOINT_TARGETS.keys())
CAMERA_CONFIGS = {
    "camera_head": TIANYI2_ROBOT_CONFIG["camera_head"],
    "camera_external_right": TIANYI2_ROBOT_CONFIG["camera_external_right"],
}


def camera_supersample_factor(camera_name: str) -> int:
    """返回某路相机的超采样倍数；未配置或未知相机一律按 1（不超采样）处理。"""
    config = CAMERA_CONFIGS.get(camera_name)
    if not isinstance(config, dict):
        return 1
    factor = int(config.get("supersample", 1))
    return factor if factor >= 1 else 1

