from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CollectionConfigError(ValueError):
    """Raised when a collection TOML is invalid."""


@dataclass(frozen=True)
class SpawnConfig:
    position: tuple[float, float, float]
    orientation_deg: tuple[float, float, float]


@dataclass(frozen=True)
class InitialStateConfig:
    left_arm: tuple[float, ...]
    right_arm: tuple[float, ...]
    left_hand: tuple[float, ...]
    right_hand: tuple[float, ...]
    tiansuo_robot_pos: tuple[float, ...]


@dataclass(frozen=True)
class ConnectionConfig:
    tiansuo_ip: str
    teleop_freq: int


@dataclass(frozen=True)
class CollectionRuntimeConfig:
    save_path: str
    state_file: str
    xrocs_req_port: int
    xrocs_timeout_ms: int
    raw_stride: int
    aligned_stride: int
    if_cpu: int
    headless: bool
    visualizer: str | None
    dry_run_no_xrocs: bool
    skip_sync_check: bool
    debug_tiansuo_action: bool
    enable_pinocchio: bool


@dataclass(frozen=True)
class RobotStorageConfig:
    save_path: str
    task_name: str
    episode_length: int
    sim_id_prefix: str


@dataclass(frozen=True)
class GamepadConfig:
    dead_zone: float
    vx_scale: float
    vy_scale: float
    yaw_scale: float
    deadman_button: str


@dataclass(frozen=True)
class NavigationConfig:
    target: tuple[float, ...]
    keyboard_targets: dict[str, tuple[float, ...]]
    position_tolerance: float
    yaw_tolerance: float
    linear_gain: float
    angular_gain: float
    linear_max: float
    angular_max: float
    angle_threshold: float
    following_offset: float
    heading_offset: float
    occupancy_yaml: str | None
    occupancy_bounds: tuple[float, float, float, float]
    occupancy_resolution: float
    occupancy_buffer_meters: float
    path_debug_image: str | None
    min_command: float


@dataclass(frozen=True)
class LowerBodyConfig:
    command_source: str
    base_command: tuple[float, float, float]
    gamepad: GamepadConfig
    navigation: NavigationConfig


@dataclass(frozen=True)
class XrCameraConfig:
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    near_plane: float


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    name: str
    description: str
    scene_catalog: Path
    scene_feature: str
    default_subtasks: tuple[str, ...]
    physics_backend: str
    source_path: Path
    scene_overrides: Path | None
    particles: ParticleConfig | None
    xr_camera: XrCameraConfig | None
    robots: dict[str, dict[str, Any]] = field(repr=False)
    # subtask id -> "none" | "left" | "right" | "both": which arm stays frozen at the
    # subtask's start pose while the operator teleoperates the other one.
    subtask_arm_lock: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ParticleConfig:
    enabled: bool
    asset_path: Path
    root_path: str
    count: int
    center: tuple[float, float, float]
    radius: float
    z_range: tuple[float, float]
    physx_mass_kg: float
    display_mass_kg: float
    seed: int
    anchor_asset: str | None = None
    anchor_mode: str = "world_bbox_top"
    anchor_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    anchor_required: bool = False
    static_display: bool = False


@dataclass(frozen=True)
class ResolvedCollectionProfile:
    task: TaskConfig
    robot_id: str
    executor: Path
    environment: str
    enabled: bool
    spawn: SpawnConfig
    initial_state: InitialStateConfig
    connection: ConnectionConfig
    runtime: CollectionRuntimeConfig
    lower_body: LowerBodyConfig | None
