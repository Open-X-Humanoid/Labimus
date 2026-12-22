from __future__ import annotations

import copy
import json
import math
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmark.collection.config_models import (
    CollectionConfigError,
    CollectionRuntimeConfig,
    ConnectionConfig,
    GamepadConfig,
    InitialStateConfig,
    LowerBodyConfig,
    NavigationConfig,
    ParticleConfig,
    ResolvedCollectionProfile,
    RobotStorageConfig,
    SpawnConfig,
    TaskConfig,
    XrCameraConfig,
)
from benchmark.teleop.arm_lock import normalize_lock_arm
from benchmark.utils.paths import resolve_repo_path

_CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
_TASK_CONFIG_ROOT = _CONFIG_ROOT / "collection_tasks"
_ROBOT_CONFIG_ROOT = _CONFIG_ROOT / "robots"
_SUPPORTED_ROBOTS = {"tienkung3", "tianyi2", "tianyi2_revo3"}
_HAND_DOF = {
    "tienkung3": 11,
    "tianyi2": 6,
    "tianyi2_revo3": 21,
}
_COLLECTION_FIELDS = {
    "save_path",
    "task_name",
    "episode_length",
    "sim_id_prefix",
    "state_file",
    "xrocs_req_port",
    "xrocs_timeout_ms",
    "raw_stride",
    "aligned_stride",
}


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CollectionConfigError(f"Collection config not found: {path}")
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as exc:
        raise CollectionConfigError(f"Invalid TOML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CollectionConfigError(f"Collection config must be a TOML table: {path}")
    return data


def _reject_unknown(mapping: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise CollectionConfigError(f"{context} contains unknown fields: {', '.join(unknown)}")


def _table(mapping: Mapping[str, Any], key: str, context: str, *, required: bool = True) -> dict[str, Any]:
    value = mapping.get(key)
    if value is None and not required:
        return {}
    if not isinstance(value, dict):
        raise CollectionConfigError(f"{context}.{key} must be a table")
    return value


def _string(mapping: Mapping[str, Any], key: str, context: str, *, default: str | None = None) -> str:
    value = mapping.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise CollectionConfigError(f"{context}.{key} must be a non-empty string")
    return value


def _number(mapping: Mapping[str, Any], key: str, context: str, *, default: float | None = None) -> float:
    value = mapping.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CollectionConfigError(f"{context}.{key} must be a number")
    return float(value)


def _integer(mapping: Mapping[str, Any], key: str, context: str, *, default: int | None = None) -> int:
    value = mapping.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise CollectionConfigError(f"{context}.{key} must be an integer")
    return value


def _boolean(mapping: Mapping[str, Any], key: str, context: str, *, default: bool | None = None) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise CollectionConfigError(f"{context}.{key} must be a boolean")
    return value


def _float_tuple(
    mapping: Mapping[str, Any],
    key: str,
    context: str,
    *,
    length: int | None = None,
) -> tuple[float, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or not all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        raise CollectionConfigError(f"{context}.{key} must be an array of numbers")
    if length is not None and len(value) != length:
        raise CollectionConfigError(f"{context}.{key} must contain {length} values, received {len(value)}")
    return tuple(float(item) for item in value)


def _resolve_path(value: str, source_path: Path) -> Path:
    expanded = Path(value).expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    return (source_path.parent / expanded).resolve()


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate_robot_override_shape(override: Mapping[str, Any], context: str) -> None:
    allowed_tables = {
        "spawn": {"position", "orientation_deg"},
        "initial_state": {"left_arm", "right_arm", "left_hand", "right_hand", "tiansuo_robot_pos"},
        "connection": {"tiansuo_ip", "teleop_freq"},
        "collection": _COLLECTION_FIELDS,
        "runtime": {
            "if_cpu",
            "headless",
            "visualizer",
            "dry_run_no_xrocs",
            "skip_sync_check",
            "debug_tiansuo_action",
            "enable_pinocchio",
        },
        "lower_body": {"command_source", "base_command"},
        "gamepad": {"dead_zone", "vx_scale", "vy_scale", "yaw_scale", "deadman_button"},
        "navigation": {
            "target",
            "keyboard_targets",
            "position_tolerance",
            "yaw_tolerance",
            "linear_gain",
            "angular_gain",
            "linear_max",
            "angular_max",
            "angle_threshold",
            "following_offset",
            "heading_offset",
            "occupancy_yaml",
            "occupancy_bounds",
            "occupancy_resolution",
            "occupancy_buffer_meters",
            "path_debug_image",
            "min_command",
        },
    }
    _reject_unknown(override, {"enabled", *allowed_tables}, context)
    for table_name, allowed_fields in allowed_tables.items():
        if table_name not in override:
            continue
        table = _table(override, table_name, context)
        _reject_unknown(table, allowed_fields, f"{context}.{table_name}")
        if table_name == "navigation" and "keyboard_targets" in table:
            keyboard_targets = _table(table, "keyboard_targets", f"{context}.navigation")
            _reject_unknown(keyboard_targets, {"a", "b", "c"}, f"{context}.navigation.keyboard_targets")


def _resolve_task_path(task_ref: str | Path) -> Path:
    reference = Path(task_ref).expanduser()
    if reference.suffix.lower() == ".toml" or reference.parent != Path("."):
        if not reference.is_absolute():
            reference = resolve_repo_path(reference)
        return reference.resolve()

    matches: list[Path] = []
    for candidate in sorted(_TASK_CONFIG_ROOT.glob("*.toml")):
        data = _load_toml(candidate)
        task_table = _table(data, "task", str(candidate))
        if str(task_table.get("id", "")) == str(task_ref):
            matches.append(candidate)
    if not matches:
        raise CollectionConfigError(
            f"Unknown task {str(task_ref)!r}; expected a task id or TOML path under {_TASK_CONFIG_ROOT}"
        )
    if len(matches) > 1:
        raise CollectionConfigError(f"Task id {str(task_ref)!r} is duplicated in: {', '.join(map(str, matches))}")
    return matches[0].resolve()


def _parse_subtask_arm_lock(
    data: dict[str, Any],
    default_subtasks: tuple[str, ...],
    source_path: Path,
) -> dict[str, str]:
    if "subtask_arm_lock" not in data:
        return {}
    table = _table(data, "subtask_arm_lock", str(source_path))
    locks: dict[str, str] = {}
    for subtask_id, value in table.items():
        normalized_id = str(subtask_id).strip().upper()
        if normalized_id not in default_subtasks:
            raise CollectionConfigError(
                f"{source_path}:subtask_arm_lock.{subtask_id} is not in default_subtasks "
                f"({', '.join(default_subtasks)})"
            )
        try:
            locks[normalized_id] = normalize_lock_arm(value)
        except ValueError as exc:
            raise CollectionConfigError(f"{source_path}:subtask_arm_lock.{subtask_id} {exc}") from exc
    return locks


def _parse_xr_camera(data: dict[str, Any], source_path: Path) -> XrCameraConfig | None:
    if "xr_camera" not in data:
        return None
    context = f"{source_path}:xr_camera"
    table = _table(data, "xr_camera", str(source_path))
    _reject_unknown(table, {"position", "orientation_wxyz", "near_plane"}, context)
    position = _float_tuple(table, "position", context, length=3)
    orientation = _float_tuple(table, "orientation_wxyz", context, length=4)
    quaternion_norm = math.sqrt(sum(value * value for value in orientation))
    if not math.isclose(quaternion_norm, 1.0, rel_tol=0.0, abs_tol=1.0e-3):
        raise CollectionConfigError(
            f"{context}.orientation_wxyz must be a normalized non-zero quaternion; norm={quaternion_norm:.6f}"
        )
    near_plane = _number(table, "near_plane", context)
    if not 0.0 < near_plane <= 1.0:
        raise CollectionConfigError(f"{context}.near_plane must be within (0, 1]")
    return XrCameraConfig(
        position=(position[0], position[1], position[2]),
        orientation_wxyz=(orientation[0], orientation[1], orientation[2], orientation[3]),
        near_plane=near_plane,
    )


def load_task_config(task_ref: str | Path) -> TaskConfig:
    source_path = _resolve_task_path(task_ref)
    data = _load_toml(source_path)
    _reject_unknown(
        data, {"task", "physics", "particles", "robots", "subtask_arm_lock", "xr_camera"}, str(source_path)
    )

    task = _table(data, "task", str(source_path))
    _reject_unknown(
        task,
        {"id", "name", "description", "scene_catalog", "scene_feature", "default_subtasks", "scene_overrides"},
        f"{source_path}:task",
    )
    task_id = _string(task, "id", f"{source_path}:task")
    name = _string(task, "name", f"{source_path}:task")
    description = _string(task, "description", f"{source_path}:task")
    scene_catalog = _resolve_path(_string(task, "scene_catalog", f"{source_path}:task"), source_path)
    if not scene_catalog.is_file():
        raise CollectionConfigError(f"Task {task_id} scene catalog not found: {scene_catalog}")
    try:
        with scene_catalog.open("r", encoding="utf-8") as file:
            catalog_data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise CollectionConfigError(f"Task {task_id} has invalid scene catalog {scene_catalog}: {exc}") from exc
    if not isinstance(catalog_data, dict) or not catalog_data:
        raise CollectionConfigError(f"Task {task_id} scene catalog must map scene ids to USD paths")

    scene_feature = _string(task, "scene_feature", f"{source_path}:task", default="rigid")
    default_subtasks_value = task.get("default_subtasks", ["A"])
    if not isinstance(default_subtasks_value, list) or not default_subtasks_value:
        raise CollectionConfigError(f"{source_path}:task.default_subtasks must be a non-empty array")
    default_subtasks = tuple(str(value).strip().upper() for value in default_subtasks_value)
    if any(not value for value in default_subtasks) or len(set(default_subtasks)) != len(default_subtasks):
        raise CollectionConfigError(f"{source_path}:task.default_subtasks must contain unique non-empty ids")

    subtask_arm_lock = _parse_subtask_arm_lock(data, default_subtasks, source_path)
    xr_camera = _parse_xr_camera(data, source_path)

    physics = _table(data, "physics", str(source_path))
    _reject_unknown(physics, {"backend"}, f"{source_path}:physics")
    physics_backend = _string(physics, "backend", f"{source_path}:physics")
    if physics_backend not in {"physx", "newton"}:
        raise CollectionConfigError(f"{source_path}:physics.backend must be 'physx' or 'newton'")

    particles = None
    if "particles" in data:
        particle_table = _table(data, "particles", str(source_path))
        _reject_unknown(
            particle_table,
            {
                "enabled", "asset_path", "root_path", "count", "center", "radius",
                "z_range", "physx_mass_kg", "display_mass_kg", "seed", "anchor_asset",
                "anchor_mode", "anchor_offset", "anchor_required", "static_display",
            },
            f"{source_path}:particles",
        )
        enabled = _boolean(particle_table, "enabled", f"{source_path}:particles", default=False)
        asset_path = _resolve_path(_string(particle_table, "asset_path", f"{source_path}:particles"), source_path)
        if enabled and not asset_path.is_file():
            raise CollectionConfigError(f"Particle asset not found: {asset_path}")
        root_path = _string(
            particle_table, "root_path", f"{source_path}:particles", default="/generated_scene/particles_dynamic"
        )
        if not root_path.startswith("/"):
            raise CollectionConfigError(f"{source_path}:particles.root_path must be an absolute USD path")
        count = _integer(particle_table, "count", f"{source_path}:particles", default=3000)
        center = _float_tuple(particle_table, "center", f"{source_path}:particles", length=3)
        z_range = _float_tuple(particle_table, "z_range", f"{source_path}:particles", length=2)
        radius = _number(particle_table, "radius", f"{source_path}:particles", default=0.02)
        physx_mass_kg = _number(particle_table, "physx_mass_kg", f"{source_path}:particles")
        display_mass_kg = _number(particle_table, "display_mass_kg", f"{source_path}:particles")
        static_display = _boolean(
            particle_table, "static_display", f"{source_path}:particles", default=False
        )
        seed = _integer(particle_table, "seed", f"{source_path}:particles", default=42)
        anchor_asset = (
            _string(particle_table, "anchor_asset", f"{source_path}:particles")
            if "anchor_asset" in particle_table
            else None
        )
        anchor_mode = _string(
            particle_table,
            "anchor_mode",
            f"{source_path}:particles",
            default="world_bbox_top",
        )
        anchor_offset = (
            _float_tuple(
                particle_table,
                "anchor_offset",
                f"{source_path}:particles",
                length=3,
            )
            if "anchor_offset" in particle_table
            else (0.0, 0.0, 0.0)
        )
        anchor_required = _boolean(
            particle_table,
            "anchor_required",
            f"{source_path}:particles",
            default=False,
        )
        if anchor_mode != "world_bbox_top":
            raise CollectionConfigError(
                f"{source_path}:particles.anchor_mode must be 'world_bbox_top'"
            )
        if anchor_required and anchor_asset is None:
            raise CollectionConfigError(
                f"{source_path}:particles.anchor_required requires anchor_asset"
            )
        if (
            count <= 0
            or radius <= 0.0
            or physx_mass_kg <= 0.0
            or display_mass_kg <= 0.0
            or z_range[0] > z_range[1]
        ):
            raise CollectionConfigError(
                f"{source_path}:particles requires count/radius/physx_mass_kg/display_mass_kg > 0 "
                "and ascending relative z_range"
            )
        particles = ParticleConfig(
            enabled=enabled,
            asset_path=asset_path,
            root_path=root_path,
            count=count,
            center=center,
            radius=radius,
            z_range=(z_range[0], z_range[1]),
            physx_mass_kg=physx_mass_kg,
            display_mass_kg=display_mass_kg,
            seed=seed,
            anchor_asset=anchor_asset,
            anchor_mode=anchor_mode,
            anchor_offset=anchor_offset,
            anchor_required=anchor_required,
            static_display=static_display,
        )

    robots = _table(data, "robots", str(source_path))
    _reject_unknown(robots, _SUPPORTED_ROBOTS, f"{source_path}:robots")
    if not robots:
        raise CollectionConfigError(f"{source_path}:robots must configure at least one robot")
    for robot_id, robot_override in robots.items():
        if not isinstance(robot_override, dict):
            raise CollectionConfigError(f"{source_path}:robots.{robot_id} must be a table")
        _validate_robot_override_shape(robot_override, f"{source_path}:robots.{robot_id}")

    scene_overrides = None
    if "scene_overrides" in task:
        scene_overrides = _resolve_path(_string(task, "scene_overrides", f"{source_path}:task"), source_path)
        if not scene_overrides.is_file():
            raise CollectionConfigError(f"Task {task_id} scene override file not found: {scene_overrides}")

    return TaskConfig(
        task_id=task_id,
        name=name,
        description=description,
        scene_catalog=scene_catalog,
        scene_feature=scene_feature,
        default_subtasks=default_subtasks,
        physics_backend=physics_backend,
        source_path=source_path,
        scene_overrides=scene_overrides,
        particles=particles,
        xr_camera=xr_camera,
        robots=robots,
        subtask_arm_lock=subtask_arm_lock,
    )


def _scene_robot_override(task: TaskConfig, scene_id: str | None, robot_id: str) -> dict[str, Any]:
    if task.scene_overrides is None or scene_id is None:
        return {}
    data = _load_toml(task.scene_overrides)
    _reject_unknown(data, {"scenes"}, str(task.scene_overrides))
    scenes = _table(data, "scenes", str(task.scene_overrides))
    scene = scenes.get(scene_id, {})
    if not isinstance(scene, dict):
        raise CollectionConfigError(f"{task.scene_overrides}:scenes.{scene_id} must be a table")
    _reject_unknown(scene, {"robots"}, f"{task.scene_overrides}:scenes.{scene_id}")
    robots = _table(scene, "robots", f"{task.scene_overrides}:scenes.{scene_id}", required=False)
    _reject_unknown(robots, _SUPPORTED_ROBOTS, f"{task.scene_overrides}:scenes.{scene_id}.robots")
    override = robots.get(robot_id, {})
    if not isinstance(override, dict):
        raise CollectionConfigError(
            f"{task.scene_overrides}:scenes.{scene_id}.robots.{robot_id} must be a table"
        )
    _validate_robot_override_shape(
        override,
        f"{task.scene_overrides}:scenes.{scene_id}.robots.{robot_id}",
    )
    return override


def _parse_spawn(data: Mapping[str, Any], context: str) -> SpawnConfig:
    _reject_unknown(data, {"position", "orientation_deg"}, context)
    return SpawnConfig(
        position=tuple(_float_tuple(data, "position", context, length=3)),
        orientation_deg=tuple(_float_tuple(data, "orientation_deg", context, length=3)),
    )


def _parse_initial_state(data: Mapping[str, Any], context: str, robot_id: str) -> InitialStateConfig:
    _reject_unknown(data, {"left_arm", "right_arm", "left_hand", "right_hand", "tiansuo_robot_pos"}, context)
    hand_size = _HAND_DOF[robot_id]
    initial_state = InitialStateConfig(
        left_arm=_float_tuple(data, "left_arm", context, length=7),
        right_arm=_float_tuple(data, "right_arm", context, length=7),
        left_hand=_float_tuple(data, "left_hand", context, length=hand_size),
        right_hand=_float_tuple(data, "right_hand", context, length=hand_size),
        tiansuo_robot_pos=_float_tuple(data, "tiansuo_robot_pos", context, length=15),
    )
    return initial_state


def _parse_navigation(data: Mapping[str, Any], context: str, source_path: Path) -> NavigationConfig:
    _reject_unknown(
        data,
        {
            "target",
            "keyboard_targets",
            "position_tolerance",
            "yaw_tolerance",
            "linear_gain",
            "angular_gain",
            "linear_max",
            "angular_max",
            "angle_threshold",
            "following_offset",
            "heading_offset",
            "occupancy_yaml",
            "occupancy_bounds",
            "occupancy_resolution",
            "occupancy_buffer_meters",
            "path_debug_image",
            "min_command",
        },
        context,
    )
    keyboard_table = _table(data, "keyboard_targets", context, required=False)
    _reject_unknown(keyboard_table, {"a", "b", "c"}, f"{context}.keyboard_targets")
    keyboard_targets = {
        key: _float_tuple(keyboard_table, key, f"{context}.keyboard_targets", length=7)
        for key in keyboard_table
    }
    occupancy_yaml = None
    if "occupancy_yaml" in data:
        occupancy_path = _resolve_path(_string(data, "occupancy_yaml", context), source_path)
        if not occupancy_path.is_file():
            raise CollectionConfigError(f"{context}.occupancy_yaml not found: {occupancy_path}")
        occupancy_yaml = str(occupancy_path)
    path_debug_image = data.get("path_debug_image")
    if path_debug_image is not None and not isinstance(path_debug_image, str):
        raise CollectionConfigError(f"{context}.path_debug_image must be a string")
    return NavigationConfig(
        target=_float_tuple(data, "target", context, length=7),
        keyboard_targets=keyboard_targets,
        position_tolerance=_number(data, "position_tolerance", context),
        yaw_tolerance=_number(data, "yaw_tolerance", context),
        linear_gain=_number(data, "linear_gain", context),
        angular_gain=_number(data, "angular_gain", context),
        linear_max=_number(data, "linear_max", context),
        angular_max=_number(data, "angular_max", context),
        angle_threshold=_number(data, "angle_threshold", context),
        following_offset=_number(data, "following_offset", context),
        heading_offset=_number(data, "heading_offset", context),
        occupancy_yaml=occupancy_yaml,
        occupancy_bounds=tuple(_float_tuple(data, "occupancy_bounds", context, length=4)),
        occupancy_resolution=_number(data, "occupancy_resolution", context),
        occupancy_buffer_meters=_number(data, "occupancy_buffer_meters", context),
        path_debug_image=path_debug_image,
        min_command=_number(data, "min_command", context),
    )


def _parse_lower_body(data: Mapping[str, Any], context: str, source_path: Path) -> LowerBodyConfig:
    lower_body = _table(data, "lower_body", context)
    _reject_unknown(lower_body, {"command_source", "base_command"}, f"{context}.lower_body")
    command_source = _string(lower_body, "command_source", f"{context}.lower_body")
    if command_source not in {"constant", "gamepad", "navigation"}:
        raise CollectionConfigError(f"{context}.lower_body.command_source has unsupported value {command_source!r}")

    gamepad = _table(data, "gamepad", context)
    _reject_unknown(gamepad, {"dead_zone", "vx_scale", "vy_scale", "yaw_scale", "deadman_button"}, f"{context}.gamepad")
    gamepad_config = GamepadConfig(
        dead_zone=_number(gamepad, "dead_zone", f"{context}.gamepad"),
        vx_scale=_number(gamepad, "vx_scale", f"{context}.gamepad"),
        vy_scale=_number(gamepad, "vy_scale", f"{context}.gamepad"),
        yaw_scale=_number(gamepad, "yaw_scale", f"{context}.gamepad"),
        deadman_button=_string(gamepad, "deadman_button", f"{context}.gamepad"),
    )
    navigation = _parse_navigation(_table(data, "navigation", context), f"{context}.navigation", source_path)
    return LowerBodyConfig(
        command_source=command_source,
        base_command=tuple(_float_tuple(lower_body, "base_command", f"{context}.lower_body", length=3)),
        gamepad=gamepad_config,
        navigation=navigation,
    )


def load_collection_profile(
    task_ref: str | Path,
    robot_id: str,
    *,
    scene_id: str | None = None,
) -> ResolvedCollectionProfile:
    if robot_id not in _SUPPORTED_ROBOTS:
        supported = ", ".join(sorted(_SUPPORTED_ROBOTS))
        raise CollectionConfigError(f"Unsupported robot {robot_id!r}; choose from {supported}")
    task = load_task_config(task_ref)
    robot_path = (_ROBOT_CONFIG_ROOT / f"{robot_id}.toml").resolve()
    robot_data = _load_toml(robot_path)
    _reject_unknown(
        robot_data,
        {"robot", "connection", "collection", "runtime", "lower_body", "gamepad", "navigation"},
        str(robot_path),
    )
    task_override = task.robots.get(robot_id, {"enabled": False})
    merged = _deep_merge(robot_data, task_override)
    merged = _deep_merge(merged, _scene_robot_override(task, scene_id, robot_id))
    _reject_unknown(
        merged,
        {
            "robot",
            "enabled",
            "spawn",
            "initial_state",
            "connection",
            "collection",
            "runtime",
            "lower_body",
            "gamepad",
            "navigation",
        },
        f"{task.source_path}:robots.{robot_id}",
    )
    enabled = _boolean(merged, "enabled", f"{task.source_path}:robots.{robot_id}", default=True)
    if not enabled:
        raise CollectionConfigError(f"Task {task.task_id} does not enable robot {robot_id}")

    robot = _table(merged, "robot", str(robot_path))
    _reject_unknown(robot, {"id", "executor", "environment"}, f"{robot_path}:robot")
    configured_id = _string(robot, "id", f"{robot_path}:robot")
    if configured_id != robot_id:
        raise CollectionConfigError(f"{robot_path}:robot.id must be {robot_id!r}, received {configured_id!r}")
    executor = _resolve_path(_string(robot, "executor", f"{robot_path}:robot"), robot_path)
    if not executor.is_file():
        raise CollectionConfigError(f"Robot {robot_id} executor not found: {executor}")

    connection = _table(merged, "connection", str(robot_path))
    _reject_unknown(connection, {"tiansuo_ip", "teleop_freq"}, f"{robot_path}:connection")
    connection_config = ConnectionConfig(
        tiansuo_ip=_string(connection, "tiansuo_ip", f"{robot_path}:connection"),
        teleop_freq=_integer(connection, "teleop_freq", f"{robot_path}:connection"),
    )
    if connection_config.teleop_freq <= 0:
        raise CollectionConfigError(f"{robot_path}:connection.teleop_freq must be positive")

    collection = _table(merged, "collection", str(robot_path))
    _reject_unknown(
        collection,
        _COLLECTION_FIELDS,
        f"{robot_path}:collection",
    )
    runtime = _table(merged, "runtime", str(robot_path))
    _reject_unknown(
        runtime,
        {
            "if_cpu",
            "headless",
            "visualizer",
            "dry_run_no_xrocs",
            "skip_sync_check",
            "debug_tiansuo_action",
            "enable_pinocchio",
        },
        f"{robot_path}:runtime",
    )
    visualizer = runtime.get("visualizer")
    if visualizer is not None and not isinstance(visualizer, str):
        raise CollectionConfigError(f"{robot_path}:runtime.visualizer must be a string")
    runtime_config = CollectionRuntimeConfig(
        save_path=_string(collection, "save_path", f"{robot_path}:collection"),
        state_file=_string(collection, "state_file", f"{robot_path}:collection"),
        xrocs_req_port=_integer(collection, "xrocs_req_port", f"{robot_path}:collection"),
        xrocs_timeout_ms=_integer(collection, "xrocs_timeout_ms", f"{robot_path}:collection"),
        raw_stride=_integer(collection, "raw_stride", f"{robot_path}:collection"),
        aligned_stride=_integer(collection, "aligned_stride", f"{robot_path}:collection"),
        if_cpu=_integer(runtime, "if_cpu", f"{robot_path}:runtime"),
        headless=_boolean(runtime, "headless", f"{robot_path}:runtime"),
        visualizer=visualizer,
        dry_run_no_xrocs=_boolean(runtime, "dry_run_no_xrocs", f"{robot_path}:runtime"),
        skip_sync_check=_boolean(runtime, "skip_sync_check", f"{robot_path}:runtime"),
        debug_tiansuo_action=_boolean(runtime, "debug_tiansuo_action", f"{robot_path}:runtime"),
        enable_pinocchio=_boolean(runtime, "enable_pinocchio", f"{robot_path}:runtime"),
    )
    if runtime_config.raw_stride <= 0 or runtime_config.aligned_stride <= 0:
        raise CollectionConfigError("collection raw_stride and aligned_stride must be positive")
    if runtime_config.xrocs_req_port <= 0 or runtime_config.xrocs_timeout_ms <= 0:
        raise CollectionConfigError("collection xRocs port and timeout must be positive")

    return ResolvedCollectionProfile(
        task=task,
        robot_id=robot_id,
        executor=executor,
        environment=_string(robot, "environment", f"{robot_path}:robot"),
        enabled=enabled,
        spawn=_parse_spawn(
            _table(merged, "spawn", str(task.source_path)),
            f"{task.source_path}:robots.{robot_id}.spawn",
        ),
        initial_state=_parse_initial_state(
            _table(merged, "initial_state", str(task.source_path)),
            f"{task.source_path}:robots.{robot_id}.initial_state",
            robot_id,
        ),
        connection=connection_config,
        runtime=runtime_config,
        lower_body=(
            _parse_lower_body(merged, f"{task.source_path}:robots.{robot_id}", task.source_path)
            if robot_id == "tienkung3"
            else None
        ),
    )


def load_robot_storage_config(robot_id: str) -> RobotStorageConfig:
    if robot_id not in _SUPPORTED_ROBOTS:
        supported = ", ".join(sorted(_SUPPORTED_ROBOTS))
        raise CollectionConfigError(f"Unsupported robot {robot_id!r}; choose from {supported}")
    robot_path = (_ROBOT_CONFIG_ROOT / f"{robot_id}.toml").resolve()
    data = _load_toml(robot_path)
    collection = _table(data, "collection", str(robot_path))
    _reject_unknown(collection, _COLLECTION_FIELDS, f"{robot_path}:collection")
    config = RobotStorageConfig(
        save_path=_string(collection, "save_path", f"{robot_path}:collection"),
        task_name=_string(collection, "task_name", f"{robot_path}:collection"),
        episode_length=_integer(collection, "episode_length", f"{robot_path}:collection"),
        sim_id_prefix=_string(collection, "sim_id_prefix", f"{robot_path}:collection"),
    )
    if config.episode_length <= 0:
        raise CollectionConfigError(f"{robot_path}:collection.episode_length must be positive")
    return config
