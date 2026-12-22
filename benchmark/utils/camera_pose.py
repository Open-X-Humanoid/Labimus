from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R


def compute_external_camera_view(
    eye_offset: Sequence[float],
    target_offset: Sequence[float],
    robot_init_position: Sequence[float] = (0.0, 0.0, 0.0),
    robot_init_orientation_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Transform collection-view eye/target offsets into world-frame positions."""
    rotation = R.from_euler("xyz", np.asarray(robot_init_orientation_deg, dtype=float), degrees=True).as_matrix()
    eye = rotation @ np.asarray(eye_offset, dtype=float) + np.asarray(robot_init_position, dtype=float)
    target = rotation @ np.asarray(target_offset, dtype=float) + np.asarray(robot_init_position, dtype=float)
    return eye, target


def external_camera_view_tuples(
    eye_offset: Sequence[float],
    target_offset: Sequence[float],
    robot_init_position: Sequence[float] = (0.0, 0.0, 0.0),
    robot_init_orientation_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return world-frame eye, target, and look-at distance for external camera setup."""
    eye, target = compute_external_camera_view(
        eye_offset,
        target_offset,
        robot_init_position,
        robot_init_orientation_deg,
    )
    return (
        (float(eye[0]), float(eye[1]), float(eye[2])),
        (float(target[0]), float(target[1]), float(target[2])),
        external_camera_view_distance(eye, target),
    )


def world_camera_pose_from_view(
    eye: Sequence[float],
    target: Sequence[float],
    *,
    up_axis: str = "Z",
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Compute world-convention camera offset pose from eye and look-at target."""
    eye_arr = np.asarray(eye, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    forward = target_arr - eye_arr
    z_axis = -forward / np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0]) if up_axis == "Z" else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 5e-3:
        alt_up = np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(alt_up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    rot_gl = np.stack([x_axis, y_axis, z_axis], axis=1)
    rot_fix = R.from_euler("XYZ", [np.pi / 2.0, -np.pi / 2.0, 0.0]).as_matrix()
    rot_world = rot_gl @ rot_fix.T
    quat_xyzw = R.from_matrix(rot_world).as_quat()
    return tuple(eye_arr.tolist()), tuple(quat_xyzw.tolist())


def external_camera_view_distance(eye: Sequence[float], target: Sequence[float]) -> float:
    """Return the look-at distance between eye and target."""
    eye_arr = np.asarray(eye, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    return float(np.linalg.norm(target_arr - eye_arr))
