from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from benchmark.configs.tianyi2_robot import (
    LEFT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    POSTURE_JOINT_NAMES,
    RIGHT_ARM_JOINTS,
    RIGHT_HAND_JOINTS,
)
from benchmark.workflow.particle_state import PARTICLE_STATE_KEY, capture_particle_state

DEFAULT_SUBTASK_IDS = ["A", "B", "C"]
# Filename suffix only — keeps TianYi2 / TienKung3 state files from overwriting each other.
ROBOT_TYPE_TIANYI2 = "tianyi"
ROBOT_TYPE_TIANYI2_REVO3 = "tianyi2_revo3"
ROBOT_TYPE_TIENKUNG3 = "tienkung3"
GRABABLE_ITEMS_ROOT_SUFFIXES = (
    "generated_scene/grabable_items",
    "grabable_items",
)
_RESTORE_EXCLUDED_POSTURE_JOINTS = {
    "first_leg_pitch_joint",
    "second_leg_pitch_joint",
    "waist_pitch_joint",
}


def parse_subtask_ids(value: str | None) -> list[str]:
    """Parse CLI subtask definitions such as ``A,B,C`` or ``ABC``."""
    if value is None or not value.strip():
        return list(DEFAULT_SUBTASK_IDS)
    if "," in value:
        subtask_ids = [item.strip().upper() for item in value.split(",") if item.strip()]
    else:
        subtask_ids = [char.upper() for char in value.strip() if not char.isspace()]
    if not subtask_ids:
        raise ValueError("Subtask list cannot be empty.")
    if len(set(subtask_ids)) != len(subtask_ids):
        raise ValueError(f"Subtask list cannot contain duplicates: {subtask_ids}")
    return subtask_ids


def subtask_state_path_from_usd(usd_path: str | Path, robot_type: str = ROBOT_TYPE_TIANYI2) -> Path:
    """Return the per-robot subtask state path next to a scene USD.

    - TianYi2: ``{stem}.tianyi.subtasks.json``
    - TienKung3: ``{stem}.tienkung3.subtasks.json``

    For TianYi2, if the new path does not exist but a legacy
    ``{stem}.subtasks.json`` does, the legacy path is returned.
    """
    usd_path_obj = Path(usd_path)
    robot = str(robot_type).strip().lower()
    preferred = usd_path_obj.with_name(f"{usd_path_obj.stem}.{robot}.subtasks.json")
    if preferred.exists():
        return preferred
    if robot == ROBOT_TYPE_TIANYI2:
        legacy = usd_path_obj.with_name(f"{usd_path_obj.stem}.subtasks.json")
        if legacy.exists():
            return legacy
    return preferred


def load_subtask_state(path: str | Path) -> dict[str, Any]:
    state_path = Path(path)
    with state_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Subtask state must be a JSON object: {state_path}")
    return data


def save_subtask_state(path: str | Path, data: dict[str, Any]) -> None:
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(f"{state_path.suffix}.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, state_path)


def _empty_subtask_state(subtask_id: str, previous_subtask_id: str | None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "start": None,
        "end": None,
        "completed": False,
    }
    if previous_subtask_id is not None:
        state["start_from"] = previous_subtask_id
    return state


def load_or_create_subtask_state(
    path: str | Path,
    *,
    scene_id: str,
    usd_path: str,
    subtask_ids: list[str],
) -> dict[str, Any]:
    state_path = Path(path)
    if state_path.exists():
        data = load_subtask_state(state_path)
        changed = _merge_subtask_ids(data, subtask_ids)
        if changed:
            save_subtask_state(state_path, data)
        return data

    states: dict[str, Any] = {}
    previous_subtask_id: str | None = None
    for subtask_id in subtask_ids:
        states[subtask_id] = _empty_subtask_state(subtask_id, previous_subtask_id)
        previous_subtask_id = subtask_id
    data = {
        "schema_version": 1,
        "scene_id": scene_id,
        "usd_path": str(usd_path),
        "subtasks": subtask_ids,
        "states": states,
    }
    save_subtask_state(state_path, data)
    return data


def _merge_subtask_ids(data: dict[str, Any], subtask_ids: list[str]) -> bool:
    states = data.setdefault("states", {})
    if not isinstance(states, dict):
        raise ValueError("Subtask state field 'states' must be an object.")
    existing_subtasks = data.get("subtasks")
    if not isinstance(existing_subtasks, list) or not existing_subtasks:
        existing_subtasks = []
    merged_subtasks = list(dict.fromkeys([str(item) for item in existing_subtasks] + subtask_ids))
    changed = merged_subtasks != existing_subtasks
    previous_subtask_id: str | None = None
    for subtask_id in merged_subtasks:
        if subtask_id not in states:
            states[subtask_id] = _empty_subtask_state(subtask_id, previous_subtask_id)
            changed = True
        elif previous_subtask_id is not None and states[subtask_id].get("start_from") != previous_subtask_id:
            states[subtask_id]["start_from"] = previous_subtask_id
            changed = True
        previous_subtask_id = subtask_id
    if changed:
        data["subtasks"] = merged_subtasks
    return changed


def get_subtask_ids(data: dict[str, Any]) -> list[str]:
    subtask_ids = data.get("subtasks", [])
    if not isinstance(subtask_ids, list) or not all(isinstance(item, str) for item in subtask_ids):
        raise ValueError("Subtask state field 'subtasks' must be a string list.")
    return subtask_ids


def get_previous_subtask_id(data: dict[str, Any], subtask_id: str) -> str | None:
    subtask_ids = get_subtask_ids(data)
    if subtask_id not in subtask_ids:
        raise KeyError(f"Unknown subtask {subtask_id!r}; supported: {', '.join(subtask_ids)}")
    index = subtask_ids.index(subtask_id)
    if index == 0:
        return None
    return subtask_ids[index - 1]


def get_subtask_record(data: dict[str, Any], subtask_id: str) -> dict[str, Any]:
    states = data.get("states")
    if not isinstance(states, dict):
        raise ValueError("Subtask state field 'states' must be an object.")
    record = states.get(subtask_id)
    if not isinstance(record, dict):
        raise KeyError(f"Subtask state does not contain {subtask_id!r}.")
    return record


def is_subtask_completed(data: dict[str, Any], subtask_id: str) -> bool:
    record = get_subtask_record(data, subtask_id)
    return bool(record.get("completed")) and record.get("end") is not None


def validate_subtask_ready(data: dict[str, Any], subtask_id: str) -> None:
    previous_subtask_id = get_previous_subtask_id(data, subtask_id)
    if previous_subtask_id is None:
        return
    if not is_subtask_completed(data, previous_subtask_id):
        raise ValueError(f"Subtask {previous_subtask_id} must be completed before collecting {subtask_id}.")


def ensure_subtask_start_from_previous(data: dict[str, Any], subtask_id: str) -> bool:
    previous_subtask_id = get_previous_subtask_id(data, subtask_id)
    if previous_subtask_id is None:
        return False
    validate_subtask_ready(data, subtask_id)
    record = get_subtask_record(data, subtask_id)
    if record.get("start") is not None:
        return False
    previous_record = get_subtask_record(data, previous_subtask_id)
    record["start"] = copy.deepcopy(previous_record["end"])
    record["start_from"] = previous_subtask_id
    return True


def get_subtask_start_state(data: dict[str, Any], subtask_id: str) -> dict[str, Any] | None:
    start_state = get_subtask_record(data, subtask_id).get("start")
    if not isinstance(start_state, dict):
        return None
    restored_state = copy.deepcopy(start_state)
    robot_state = restored_state.get("robot")
    if not isinstance(robot_state, dict):
        return restored_state
    # Preserve serialized values on disk, but avoid carrying lower-body drift into the next subtask.
    robot_state.pop("waist", None)
    posture_joints = robot_state.get("posture_joints")
    if isinstance(posture_joints, dict):
        for joint_name in _RESTORE_EXCLUDED_POSTURE_JOINTS:
            posture_joints.pop(joint_name, None)
    return restored_state


def mark_subtask_start(path: str | Path, subtask_id: str, start_state: dict[str, Any]) -> dict[str, Any]:
    data = load_subtask_state(path)
    record = get_subtask_record(data, subtask_id)
    if record.get("start") is None:
        record["start"] = start_state
        save_subtask_state(path, data)
    return data


def mark_subtask_end(path: str | Path, subtask_id: str, end_state: dict[str, Any]) -> dict[str, Any]:
    data = load_subtask_state(path)
    record = get_subtask_record(data, subtask_id)
    is_recollecting = bool(record.get("completed")) or record.get("end") is not None
    if is_recollecting:
        record.pop("end", None)
        record["completed"] = False
        _clear_downstream_subtask_states(data, subtask_id)
    if record.get("start") is None:
        record["start"] = copy.deepcopy(end_state)
    record["end"] = end_state
    record["completed"] = True
    save_subtask_state(path, data)
    return data


def _clear_downstream_subtask_states(data: dict[str, Any], subtask_id: str) -> None:
    subtask_ids = get_subtask_ids(data)
    if subtask_id not in subtask_ids:
        return
    for downstream_subtask_id in subtask_ids[subtask_ids.index(subtask_id) + 1 :]:
        downstream_record = get_subtask_record(data, downstream_subtask_id)
        downstream_record["start"] = None
        downstream_record["end"] = None
        downstream_record["completed"] = False


def format_subtask_status(data: dict[str, Any]) -> str:
    parts = []
    for subtask_id in get_subtask_ids(data):
        if is_subtask_completed(data, subtask_id):
            status = "collected"
        else:
            previous_subtask_id = get_previous_subtask_id(data, subtask_id)
            if previous_subtask_id is not None and not is_subtask_completed(data, previous_subtask_id):
                status = f"pending {previous_subtask_id}"
            else:
                status = "pending"
        parts.append(f"{subtask_id}({status})")
    return " ".join(parts)


def command_from_state(
    state: dict[str, Any] | None,
    default_command: dict[str, list[float]],
) -> dict[str, list[float]]:
    if state is None:
        return copy.deepcopy(default_command)
    robot_state = state.get("robot")
    if not isinstance(robot_state, dict):
        return copy.deepcopy(default_command)
    command = copy.deepcopy(default_command)
    for key in ("left_arm", "right_arm", "left_hand", "right_hand"):
        values = robot_state.get(key)
        if isinstance(values, list):
            command[key] = [float(value) for value in values]
    return command


def robot_pos_from_state(
    state: dict[str, Any] | None,
    default_robot_pos: list[float],
    command: dict[str, list[float]] | None = None,
    *,
    include_waist: bool = True,
) -> list[float]:
    if state is None:
        if command is None:
            return list(default_robot_pos) if include_waist else list(default_robot_pos[:14])
        robot_pos = [*command["left_arm"], *command["right_arm"]]
        if include_waist:
            robot_pos.append(float(default_robot_pos[14]))
        return robot_pos
    robot_state = state.get("robot")
    if not isinstance(robot_state, dict):
        return list(default_robot_pos) if include_waist else list(default_robot_pos[:14])
    if command is not None:
        left_arm = command["left_arm"]
        right_arm = command["right_arm"]
    else:
        left_arm = robot_state.get("left_arm")
        right_arm = robot_state.get("right_arm")
    if not isinstance(left_arm, list) or not isinstance(right_arm, list):
        if command is None:
            return list(default_robot_pos)
        left_arm = command["left_arm"]
        right_arm = command["right_arm"]
    waist = robot_state.get("waist", default_robot_pos[14])
    if isinstance(waist, list):
        waist_value = float(waist[0]) if waist else float(default_robot_pos[14])
    else:
        waist_value = float(waist)
    robot_pos = [*[float(value) for value in left_arm], *[float(value) for value in right_arm]]
    if include_waist:
        robot_pos.append(waist_value)
    return robot_pos


DEVICE_STATE_KEY = "devices"


def capture_runtime_state(
    adapter: Any,
    env_prim_path: str,
    *,
    particles_payload: str | None = None,
    runtime_behavior: Any | None = None,
) -> dict[str, Any]:
    """Snapshot everything the next subtask needs to start from where this one ended.

    ``particles_payload`` is the task's ``--particles_config_json``; pass it for tasks with
    a ``[particles]`` table so the granular material is captured alongside the robot and
    the layout objects. Without it the ``particles`` field is simply absent and restoring
    behaves exactly as it did before particle snapshots existed.

    ``runtime_behavior`` is the task's entry from ``benchmark/collection/runtime_behaviors``;
    pass it so device state that lives only in the collection process -- whether the balance
    has been tared, say -- rides along into the next subtask. Each subtask runs as its own
    process, so anything not written here is gone when the next one starts: that is exactly
    how 101's tare used to be lost between subtasks D and E. Same optional-key convention as
    ``particles`` above: no behavior, or a behavior with nothing to report, leaves the
    ``devices`` field absent and every existing archive keeps loading unchanged.
    """
    env = getattr(adapter, "env", None)
    instance_names = getattr(adapter, "layout_instance_names", None)
    state: dict[str, Any] = {
        "robot": adapter.get_collection_robot_state(),
        "objects": collect_grabable_item_states(
            env_prim_path,
            env=env,
            instance_names=instance_names,
        ),
    }
    particles = capture_particle_state(env_prim_path, particles_payload)
    if particles is not None:
        state[PARTICLE_STATE_KEY] = particles
    devices = capture_device_state(runtime_behavior)
    if devices:
        state[DEVICE_STATE_KEY] = devices
    return state


def capture_device_state(runtime_behavior: Any | None) -> dict[str, Any]:
    """Ask a runtime behavior for the device state worth carrying into the next subtask.
    Behaviors that have none (the no-op default, 109's stirrer) simply do not implement
    ``capture_state`` and get an empty dict."""
    capture = getattr(runtime_behavior, "capture_state", None)
    if capture is None:
        return {}
    captured = capture()
    return dict(captured) if isinstance(captured, dict) else {}


def apply_runtime_state(
    state: dict[str, Any] | None,
    env_prim_path: str,
    *,
    env: Any | None = None,
) -> None:
    """Restore the layout objects of a subtask start state.

    Particles are deliberately NOT restored here: the PhysX simulation view they have to be
    written through may not be ready on the frame the scene resets, so the collection
    scripts drive that through ``benchmark/workflow/particle_state.py``'s ``ParticleRestorer``
    (schedule on reset, pump each frame) instead.
    """
    if not state:
        return
    objects = state.get("objects")
    if isinstance(objects, dict):
        apply_grabable_item_states(objects, env_prim_path, env=env)


def _get_stage():
    import omni.usd

    return omni.usd.get_context().get_stage()


def _is_valid_prim(prim: Any) -> bool:
    return bool(prim and prim.IsValid())


def _resolve_grabable_items_root(stage: Any, env_prim_path: str) -> Any | None:
    candidate_roots = [f"{env_prim_path}/{suffix}" for suffix in GRABABLE_ITEMS_ROOT_SUFFIXES]
    candidate_roots.extend(f"{env_prim_path}/tianyi2_scene/{suffix}" for suffix in GRABABLE_ITEMS_ROOT_SUFFIXES)
    for root_path in candidate_roots:
        prim = stage.GetPrimAtPath(root_path)
        if _is_valid_prim(prim):
            return prim
    return None


def collect_grabable_item_states(
    env_prim_path: str,
    *,
    env: Any | None = None,
    instance_names: list[str] | None = None,
) -> dict[str, Any]:
    if env is not None and instance_names:
        from benchmark.scenes.layout import collect_layout_object_states_from_env

        scene_objects = collect_layout_object_states_from_env(
            env,
            instance_names,
            env_prim_path=env_prim_path,
        )
        if scene_objects:
            return scene_objects

    stage = _get_stage()
    root_prim = _resolve_grabable_items_root(stage, env_prim_path)
    if root_prim is None:
        print(f"[Tianyi2Subtasks] Missing grabable_items root under {env_prim_path}", flush=True)
        return {}

    objects: dict[str, Any] = {}
    for prim in root_prim.GetChildren():
        if not _is_valid_prim(prim):
            continue
        pose = _read_prim_pose(prim)
        if pose is None:
            continue
        objects[prim.GetName()] = {
            "name": prim.GetName(),
            "prim_path": str(prim.GetPath()),
            **pose,
        }
    return objects


def apply_grabable_item_states(
    objects: dict[str, Any],
    env_prim_path: str,
    *,
    env: Any | None = None,
) -> None:
    stage = _get_stage()
    for name, object_state in objects.items():
        if not isinstance(object_state, dict):
            continue
        if env is not None and _apply_state_to_scene_entity(env, str(name), object_state):
            continue
        prim_path = object_state.get("prim_path")
        prim = stage.GetPrimAtPath(str(prim_path)) if prim_path else None
        if not _is_valid_prim(prim):
            root_prim = _resolve_grabable_items_root(stage, env_prim_path)
            prim = root_prim.GetChild(str(name)) if root_prim is not None else None
        if not _is_valid_prim(prim):
            print(f"[Tianyi2Subtasks] Skipping missing object prim: {prim_path or name}", flush=True)
            continue
        position = object_state.get("local_position") or object_state.get("world_position")
        quat_xyzw = object_state.get("local_quat_xyzw") or object_state.get("world_quat_xyzw")
        if not isinstance(position, list) or not isinstance(quat_xyzw, list):
            print(f"[Tianyi2Subtasks] Skipping object state without pose: {name}", flush=True)
            continue
        _write_prim_local_pose(prim, position, quat_xyzw, object_state.get("scale"))


def _apply_state_to_scene_entity(env: Any, name: str, object_state: dict[str, Any]) -> bool:
    import torch

    unwrapped = env.unwrapped
    if name not in unwrapped.scene.keys():
        return False
    entity = unwrapped.scene[name]
    if not hasattr(entity, "write_root_pose_to_sim"):
        return False

    position = object_state.get("world_position") or object_state.get("local_position")
    quat_xyzw = object_state.get("world_quat_xyzw") or object_state.get("local_quat_xyzw")
    if (
        not isinstance(position, list)
        or not isinstance(quat_xyzw, list)
        or len(position) != 3
        or len(quat_xyzw) != 4
    ):
        return False

    device = unwrapped.device
    env_ids = torch.tensor([0], device=device, dtype=torch.long)
    pose = torch.tensor(
        [[float(position[0]), float(position[1]), float(position[2]), *[float(v) for v in quat_xyzw]]],
        device=device,
        dtype=torch.float32,
    )
    try:
        entity.write_root_pose_to_sim(pose, env_ids=env_ids)
    except TypeError:
        entity.write_root_pose_to_sim(pose)

    zero_vel = torch.zeros((1, 6), device=device, dtype=torch.float32)
    if hasattr(entity, "write_root_velocity_to_sim"):
        try:
            entity.write_root_velocity_to_sim(zero_vel, env_ids=env_ids)
        except TypeError:
            entity.write_root_velocity_to_sim(zero_vel)
    elif hasattr(entity, "write_root_state_to_sim"):
        root_state = torch.zeros((1, 13), device=device, dtype=torch.float32)
        root_state[:, :7] = pose
        try:
            entity.write_root_state_to_sim(root_state, env_ids=env_ids)
        except TypeError:
            entity.write_root_state_to_sim(root_state)
    _apply_articulation_joint_state(entity, object_state, unwrapped, env_ids)
    return True


def _apply_articulation_joint_state(entity: Any, object_state: dict[str, Any], env: Any, env_ids: Any) -> None:
    import torch
    import warp as wp

    joint_names = object_state.get("joint_names")
    joint_pos_values = object_state.get("joint_pos")
    if not isinstance(joint_names, list) or not isinstance(joint_pos_values, list) or not joint_names:
        return
    if len(joint_names) != len(joint_pos_values):
        print(
            f"[Tianyi2Subtasks] Skipping joint state restore, joint_names/joint_pos mismatch: "
            f"{len(joint_names)} != {len(joint_pos_values)}",
            flush=True,
        )
        return
    if not all(isinstance(joint_name, str) for joint_name in joint_names):
        return
    if not hasattr(entity, "find_joints") or not hasattr(entity, "write_joint_position_to_sim_index"):
        return

    joint_ids, _ = entity.find_joints(joint_names, preserve_order=True)
    if len(joint_ids) != len(joint_names):
        print(f"[Tianyi2Subtasks] Skipping joint state restore, missing joints: {joint_names}", flush=True)
        return

    device = env.device
    joint_pos = wp.to_torch(entity.data.joint_pos)[env_ids].clone()
    if hasattr(entity.data, "joint_vel"):
        joint_vel = wp.to_torch(entity.data.joint_vel)[env_ids].clone()
    else:
        joint_vel = torch.zeros_like(joint_pos)

    target_pos = torch.tensor(
        [[float(value) for value in joint_pos_values]],
        device=device,
        dtype=joint_pos.dtype,
    )
    joint_vel_values = object_state.get("joint_vel")
    if isinstance(joint_vel_values, list) and len(joint_vel_values) == len(joint_names):
        target_vel = torch.tensor(
            [[float(value) for value in joint_vel_values]],
            device=device,
            dtype=joint_vel.dtype,
        )
    else:
        target_vel = torch.zeros_like(target_pos, dtype=joint_vel.dtype)

    joint_pos[:, joint_ids] = target_pos
    joint_vel[:, joint_ids] = target_vel
    entity.write_joint_position_to_sim_index(position=target_pos, joint_ids=joint_ids, env_ids=env_ids)
    if hasattr(entity, "write_joint_velocity_to_sim_index"):
        entity.write_joint_velocity_to_sim_index(velocity=target_vel, joint_ids=joint_ids, env_ids=env_ids)
    elif hasattr(entity, "write_joint_state_to_sim"):
        try:
            entity.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        except TypeError:
            entity.write_joint_state_to_sim(joint_pos, joint_vel)


def _read_prim_pose(prim: Any) -> dict[str, Any] | None:
    from pxr import Usd, UsdGeom

    if not prim.IsA(UsdGeom.Xformable):
        return None
    xformable = UsdGeom.Xformable(prim)
    local_matrix = xformable.GetLocalTransformation()
    if isinstance(local_matrix, tuple):
        local_matrix = local_matrix[0]
    world_matrix = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    scale = _read_scale(xformable)
    return {
        "local_position": _matrix_translation(local_matrix),
        "local_quat_xyzw": _matrix_quat_xyzw(local_matrix),
        "world_position": _matrix_translation(world_matrix),
        "world_quat_xyzw": _matrix_quat_xyzw(world_matrix),
        "scale": scale,
    }


def _read_scale(xformable: Any) -> list[float] | None:
    from pxr import UsdGeom

    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            value = op.Get()
            if value is not None:
                return [float(value[0]), float(value[1]), float(value[2])]
    return None


def _matrix_translation(matrix: Any) -> list[float]:
    translation = matrix.ExtractTranslation()
    return [float(translation[0]), float(translation[1]), float(translation[2])]


def _matrix_quat_xyzw(matrix: Any) -> list[float]:
    quat = matrix.ExtractRotationQuat()
    imaginary = quat.GetImaginary()
    return [float(imaginary[0]), float(imaginary[1]), float(imaginary[2]), float(quat.GetReal())]


def apply_prim_local_pose(
    prim: Any,
    position: list[float],
    quat_xyzw: list[float],
    scale: list[float] | None,
) -> None:
    """Set local translate/orient/scale on a USD Xform prim."""
    _write_prim_local_pose(prim, position, quat_xyzw, scale)


def _write_prim_local_pose(
    prim: Any,
    position: list[float],
    quat_xyzw: list[float],
    scale: list[float] | None,
) -> None:
    from pxr import Gf, UsdGeom

    xformable = UsdGeom.Xformable(prim)
    current_scale = scale or _read_scale(xformable)

    def existing_op(name: str) -> Any | None:
        """Return a composed xform op even when it is absent from op order."""
        attribute = prim.GetAttribute(name)
        if not attribute or not attribute.IsValid():
            return None
        return UsdGeom.XformOp(attribute)

    def vec3_for_precision(precision: Any, values: list[float]) -> Any:
        if precision == UsdGeom.XformOp.PrecisionHalf:
            return Gf.Vec3h(*values)
        if precision == UsdGeom.XformOp.PrecisionFloat:
            return Gf.Vec3f(*values)
        return Gf.Vec3d(*values)

    def quat_for_precision(precision: Any, real: float, imaginary: list[float]) -> Any:
        if precision == UsdGeom.XformOp.PrecisionHalf:
            return Gf.Quath(real, *imaginary)
        if precision == UsdGeom.XformOp.PrecisionFloat:
            return Gf.Quatf(real, *imaginary)
        return Gf.Quatd(real, *imaginary)

    # ClearXformOpOrder only clears ordering metadata; it does not remove
    # xformOp attributes supplied by a referenced asset.  Capture those ops
    # first so assets authored with float precision can be updated without
    # attempting to recreate the same property as a double-precision op.
    translate_op = existing_op("xformOp:translate")
    orient_op = existing_op("xformOp:orient")
    scale_op = existing_op("xformOp:scale")
    xformable.ClearXformOpOrder()

    if translate_op is None:
        translate_op = xformable.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
    position_values = [float(position[0]), float(position[1]), float(position[2])]
    translate_op.Set(vec3_for_precision(translate_op.GetPrecision(), position_values))

    qx, qy, qz, qw = [float(value) for value in quat_xyzw]
    if orient_op is None:
        orient_op = xformable.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
    orient_op.Set(quat_for_precision(orient_op.GetPrecision(), qw, [qx, qy, qz]))

    ordered_ops = [translate_op, orient_op]
    if current_scale is not None:
        if scale_op is None:
            scale_op = xformable.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble)
        scale_values = [
            float(current_scale[0]),
            float(current_scale[1]),
            float(current_scale[2]),
        ]
        scale_op.Set(
            vec3_for_precision(scale_op.GetPrecision(), scale_values)
        )
        ordered_ops.append(scale_op)
    xformable.SetXformOpOrder(ordered_ops)


__all__ = [
    "LEFT_ARM_JOINTS",
    "RIGHT_ARM_JOINTS",
    "LEFT_HAND_JOINTS",
    "RIGHT_HAND_JOINTS",
    "POSTURE_JOINT_NAMES",
    "ROBOT_TYPE_TIANYI2",
    "ROBOT_TYPE_TIANYI2_REVO3",
    "ROBOT_TYPE_TIENKUNG3",
    "apply_runtime_state",
    "capture_runtime_state",
    "command_from_state",
    "format_subtask_status",
    "get_subtask_start_state",
    "load_or_create_subtask_state",
    "load_subtask_state",
    "mark_subtask_end",
    "mark_subtask_start",
    "parse_subtask_ids",
    "robot_pos_from_state",
    "subtask_state_path_from_usd",
]
