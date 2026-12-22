"""Pinned H3 held-object boundary starts for 106-B and 106-D evaluations."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def load_held_start(path: str | Path, step: str) -> tuple[dict, str]:
    step = str(step).upper()
    if step not in ("B", "D"):
        raise ValueError("held-start restoration is defined only for 106-B and 106-D")
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    expected = f"labimus_106_{step.lower()}_held_start_v1"
    if data.get("schema") != expected or data.get("task") != "106" or data.get("robot_type") != "tianyi2_revo3":
        raise ValueError(f"held-start reference must use {expected} for task 106 / Revo 3")
    robot = data.get("robot")
    expected_sizes = {"left_arm": 7, "right_arm": 7, "left_hand": 21, "right_hand": 21}
    if not isinstance(robot, dict):
        raise ValueError("held-start robot mapping is missing")
    for key, size in expected_sizes.items():
        values = robot.get(key)
        if not isinstance(values, list) or len(values) != size or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in values
        ):
            raise ValueError(f"held-start {key} must contain {size} finite values")
    gun = data.get("gun")
    if not isinstance(gun, dict) or gun.get("name") != "Pipette_gun_blue_13":
        raise ValueError("held-start must pin Pipette_gun_blue_13")
    if len(gun.get("world_position", [])) != 3 or len(gun.get("world_quat_xyzw", [])) != 4:
        raise ValueError("held-start pipette pose is malformed")
    if len(gun.get("joint_names", [])) != len(gun.get("joint_pos", [])):
        raise ValueError("held-start pipette joint arrays differ in length")
    return data, hashlib.sha256(raw).hexdigest()


def robot_joint_positions(data: dict) -> dict[str, float]:
    from benchmark.configs.tianyi2_robot import TIANYI2_ROBOT_CONFIG
    from benchmark.configs.tianyi2_revo3_robot import TIANYI2_REVO3_ROBOT_CONFIG

    robot = data["robot"]
    result = {}
    for key, names in (
        ("left_arm", TIANYI2_ROBOT_CONFIG["l_arm_joint_name"]),
        ("right_arm", TIANYI2_ROBOT_CONFIG["r_arm_joint_name"]),
        ("left_hand", TIANYI2_REVO3_ROBOT_CONFIG["l_ee_joint_name"]),
        ("right_hand", TIANYI2_REVO3_ROBOT_CONFIG["r_ee_joint_name"]),
    ):
        result.update((name, float(value)) for name, value in zip(names, robot[key], strict=True))
    result.update({name: float(value) for name, value in robot.get("posture_joints", {}).items()})
    if "waist" in robot:
        result["waist_pitch_joint"] = float(robot["waist"])
    return result


def restore_held_start_on_resets(env, data: dict) -> None:
    """Wrap the native reset hook so held prop pose is restored on every episode reset."""
    native_reset_idx = env._reset_idx

    def reset_idx(env_ids):
        native_reset_idx(env_ids)
        ids = env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
        if ids and 0 not in ids:
            return
        from benchmark.workflow.subtasks import apply_runtime_state

        root = env.scene.env_prim_paths[0]
        gun = dict(data["gun"])
        gun["prim_path"] = f"{root}/generated_scene/grabable_items/Pipette_gun_blue_13"
        apply_runtime_state({"objects": {"Pipette_gun_blue_13": gun}}, root, env=env)
        env.sim.forward()
        env.scene.update(0.0)

    env._reset_idx = reset_idx


def clamp_joint_positions(
    positions: dict[str, float],
    limits: dict[str, tuple[float, float]],
    *,
    tolerance: float = 0.0011,
) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    """Clamp only rounded boundary values that miss a valid limit by <= tolerance radians."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("joint-limit rounding tolerance must be finite and nonnegative")
    result = dict(positions)
    adjustments = []
    for name, value in positions.items():
        if name not in limits:
            continue
        low, high = limits[name]
        clipped = min(max(float(value), low), high)
        delta = abs(clipped - float(value))
        if delta == 0:
            continue
        if delta > tolerance:
            raise ValueError(
                f"Initial joint {name} exceeds USD joint-limit rounding tolerance: "
                f"{value} outside [{low}, {high}] by {delta} rad"
            )
        result[name] = clipped
        adjustments.append({"joint": name, "requested_rad": float(value),
                            "applied_rad": clipped, "delta_rad": delta})
    return result, adjustments


def usd_joint_limits(robot_usd_path: str | Path) -> dict[str, tuple[float, float]]:
    """Read named revolute limits from the configured robot USD in radians."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(robot_usd_path))
    if stage is None:
        raise ValueError(f"Cannot open robot USD for held-start limits: {robot_usd_path}")
    limits: dict[str, tuple[float, float]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        if lower is None or upper is None:
            continue
        name = prim.GetName()
        if name in limits:
            raise ValueError(f"Duplicate revolute joint name in robot USD: {name}")
        limits[name] = (math.radians(float(lower)), math.radians(float(upper)))
    return limits
