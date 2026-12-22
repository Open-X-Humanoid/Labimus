from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.scenes.asset_resolver import get_asset_metadata, resolve_asset_usd_path
from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.utils.pose import Pose

logger = logging.getLogger(__name__)

GENERATED_SCENE_PRIM_SUFFIX = "generated_scene"
CHEMISTRY_LAB_ROOM_PRIM_NAME = "chemistry_lab_room"
ROOM_PRIM_SUFFIX = f"{GENERATED_SCENE_PRIM_SUFFIX}/{CHEMISTRY_LAB_ROOM_PRIM_NAME}"
GRABABLE_ITEMS_PRIM_SUFFIX = f"{GENERATED_SCENE_PRIM_SUFFIX}/grabable_items"
_TIANYI2_SCENE_GRABABLE_SUFFIX = "tianyi2_scene/grabable_items"
_LEGACY_GRABABLE_PRIM_PREFIX = "/generated_scene/grabable_items/"


@dataclass(frozen=True)
class SceneLayoutContainer:
    instance_name: str
    registry_name: str
    position_xyz: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    scale: tuple[float, float, float]


@dataclass(frozen=True)
class SceneLayoutItem:
    instance_name: str
    registry_name: str
    position_xyz: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    scale: tuple[float, float, float]


@dataclass(frozen=True)
class ParsedSceneLayout:
    containers: tuple[SceneLayoutContainer, ...]
    container_json_paths: tuple[str | None, ...]
    items: tuple[SceneLayoutItem, ...]


def layout_json_path_from_reference_usd(reference_usd_path: str | Path) -> Path:
    reference_path = Path(reference_usd_path)
    return reference_path.with_suffix(".json")


def load_scene_layout_json(layout_json_path: str | Path) -> dict[str, Any]:
    layout_path = Path(layout_json_path)
    if not layout_path.exists():
        raise FileNotFoundError(f"Scene layout JSON not found: {layout_path}")
    with layout_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Scene layout JSON must be an object: {layout_path}")
    return data


def parse_scene_layout_items(layout_data: dict[str, Any]) -> list[SceneLayoutItem]:
    container = layout_data.get("container")
    if not isinstance(container, dict):
        raise ValueError("Scene layout JSON must contain a 'container' object.")
    raw_items = container.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("Scene layout JSON container.items must be a list.")

    parsed_items: list[SceneLayoutItem] = []
    for item_entry in raw_items:
        if not isinstance(item_entry, dict) or len(item_entry) != 1:
            raise ValueError(f"Invalid scene layout item entry: {item_entry!r}")
        instance_name, payload = next(iter(item_entry.items()))
        if not isinstance(instance_name, str) or not isinstance(payload, dict):
            raise ValueError(f"Invalid scene layout item entry: {item_entry!r}")

        registry_name = payload.get("name")
        if not isinstance(registry_name, str) or not registry_name:
            raise ValueError(f"Scene layout item {instance_name!r} is missing a valid 'name'.")

        layout_prim_path = payload.get("prim_path")
        if isinstance(layout_prim_path, str) and layout_prim_path.strip():
            expected_legacy = f"{_LEGACY_GRABABLE_PRIM_PREFIX}{instance_name}"
            normalized = layout_prim_path if layout_prim_path.startswith("/") else f"/{layout_prim_path}"
            if normalized.rstrip("/") != expected_legacy:
                raise ValueError(
                    f"Scene layout item {instance_name!r} prim_path {layout_prim_path!r} "
                    f"does not match expected {expected_legacy!r}."
                )

        position = payload.get("pos")
        orient = payload.get("orient")
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError(f"Scene layout item {instance_name!r} must provide pos=[x, y, z].")
        if not isinstance(orient, list) or len(orient) != 4:
            raise ValueError(f"Scene layout item {instance_name!r} must provide orient=[w, x, y, z].")

        scale_raw = payload.get("scale", [1.0, 1.0, 1.0])
        if not isinstance(scale_raw, list) or len(scale_raw) != 3:
            raise ValueError(f"Scene layout item {instance_name!r} must provide scale=[sx, sy, sz].")

        parsed_items.append(
            SceneLayoutItem(
                instance_name=instance_name,
                registry_name=registry_name,
                position_xyz=(float(position[0]), float(position[1]), float(position[2])),
                rotation_xyzw=_orient_wxyz_to_xyzw(orient),
                scale=(float(scale_raw[0]), float(scale_raw[1]), float(scale_raw[2])),
            )
        )
    return parsed_items


def parse_scene_layout_container(
    container: dict[str, Any],
    *,
    instance_name: str | None = None,
) -> SceneLayoutContainer:
    registry_name = container.get("name")
    if not isinstance(registry_name, str) or not registry_name:
        raise ValueError("Scene layout container must provide a non-empty 'name'.")

    scale_raw = container.get("scale_norm", container.get("scale", [1.0, 1.0, 1.0]))
    if not isinstance(scale_raw, list) or len(scale_raw) != 3:
        raise ValueError(f"Scene layout container {registry_name!r} must provide scale_norm=[sx, sy, sz].")

    if isinstance(container.get("pos"), list) and len(container["pos"]) == 3:
        position = container["pos"]
    else:
        offset = container.get("offset", [0.0, 0.0, 0.0])
        if not isinstance(offset, list) or len(offset) != 3:
            raise ValueError(f"Scene layout container {registry_name!r} must provide offset=[x, y, z].")
        position = offset

    if isinstance(container.get("orient"), list) and len(container["orient"]) == 4:
        rotation_xyzw = _orient_wxyz_to_xyzw(container["orient"])
    else:
        rotation_xyzw = (0.0, 0.0, 0.0, 1.0)

    return SceneLayoutContainer(
        instance_name=instance_name or registry_name,
        registry_name=registry_name,
        position_xyz=(float(position[0]), float(position[1]), float(position[2])),
        rotation_xyzw=rotation_xyzw,
        scale=(float(scale_raw[0]), float(scale_raw[1]), float(scale_raw[2])),
    )


def parse_scene_layout(layout_data: dict[str, Any]) -> ParsedSceneLayout:
    container = layout_data.get("container")
    if not isinstance(container, dict):
        raise ValueError("Scene layout JSON must contain a 'container' object.")

    if isinstance(container.get("name"), str):
        container_entries = [(None, container)]
    else:
        container_entries = list(container.items())
    if not container_entries:
        raise ValueError("Scene layout JSON must contain at least one container.")

    layout_containers: list[SceneLayoutContainer] = []
    container_json_paths: list[str | None] = []
    layout_items: list[SceneLayoutItem] = []
    for container_instance_name, container_payload in container_entries:
        if not isinstance(container_payload, dict):
            raise ValueError(f"Invalid scene layout container: {container_instance_name!r}")
        layout_containers.append(
            parse_scene_layout_container(container_payload, instance_name=container_instance_name)
        )
        json_path = container_payload.get("path")
        container_json_paths.append(json_path if isinstance(json_path, str) else None)
        layout_items.extend(parse_scene_layout_items({"container": container_payload}))

    return ParsedSceneLayout(
        containers=tuple(layout_containers),
        container_json_paths=tuple(container_json_paths),
        items=tuple(layout_items),
    )


def resolve_layout_asset_usd_path(
    asset_registry: Any,
    registry_name: str,
    *,
    json_path: str | None = None,
) -> Path:
    del asset_registry
    return resolve_asset_usd_path(registry_name, json_path=json_path)


def arena_layout_container_prim_path(instance_name: str, *, env_prim_path: str) -> str:
    return f"{env_prim_path.rstrip('/')}/{GENERATED_SCENE_PRIM_SUFFIX}/{instance_name}"


def arena_generated_scene_root(env_prim_path: str) -> str:
    return f"{env_prim_path.rstrip('/')}/{GENERATED_SCENE_PRIM_SUFFIX}"


def arena_layout_asset_prim_path(instance_name: str, *, env_prim_path: str) -> str:
    return f"{env_prim_path.rstrip('/')}/{GRABABLE_ITEMS_PRIM_SUFFIX}/{instance_name}"


def arena_chemistry_lab_room_prim_path(*, env_prim_path: str) -> str:
    return f"{env_prim_path.rstrip('/')}/{ROOM_PRIM_SUFFIX}"


def layout_asset_prim_path_regex(instance_name: str) -> str:
    return f"{{ENV_REGEX_NS}}/{GRABABLE_ITEMS_PRIM_SUFFIX}/{instance_name}"


def layout_container_prim_path_regex(instance_name: str) -> str:
    return f"{{ENV_REGEX_NS}}/{GENERATED_SCENE_PRIM_SUFFIX}/{instance_name}"


def layout_room_prim_path_regex() -> str:
    return f"{{ENV_REGEX_NS}}/{ROOM_PRIM_SUFFIX}"


def _layout_entity_to_spawn_spec(
    asset_registry: Any,
    *,
    instance_name: str,
    registry_name: str,
    position_xyz: tuple[float, float, float],
    rotation_xyzw: tuple[float, float, float, float],
    scale: tuple[float, float, float],
    json_path: str | None = None,
) -> dict[str, Any]:
    usd_path = resolve_layout_asset_usd_path(asset_registry, registry_name, json_path=json_path)
    return {
        "instance_name": instance_name,
        "usd_path": str(usd_path),
        "position_xyz": list(position_xyz),
        "rotation_xyzw": list(rotation_xyzw),
        "scale": list(scale),
    }


def layout_container_to_spawn_spec(
    asset_registry: Any,
    container: SceneLayoutContainer,
    *,
    json_path: str | None = None,
) -> dict[str, Any]:
    return _layout_entity_to_spawn_spec(
        asset_registry,
        instance_name=container.instance_name,
        registry_name=container.registry_name,
        position_xyz=container.position_xyz,
        rotation_xyzw=container.rotation_xyzw,
        scale=container.scale,
        json_path=json_path,
    )


def layout_items_to_spawn_specs(asset_registry: Any, layout_items: list[SceneLayoutItem]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for layout_item in layout_items:
        specs.append(
            _layout_entity_to_spawn_spec(
                asset_registry,
                instance_name=layout_item.instance_name,
                registry_name=layout_item.registry_name,
                position_xyz=layout_item.position_xyz,
                rotation_xyzw=layout_item.rotation_xyzw,
                scale=layout_item.scale,
            )
        )
    return specs


def _spawn_usd_reference_at_path(
    stage: Any,
    *,
    prim_path: str,
    usd_path: Path,
    position_xyz: list[float],
    rotation_xyzw: list[float],
    scale: list[float] | None,
) -> None:
    from pxr import Sdf

    from benchmark.workflow.subtasks import apply_prim_local_pose

    if not usd_path.is_file():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    prim = stage.GetPrimAtPath(prim_path)
    if prim and prim.IsValid():
        stage.RemovePrim(Sdf.Path(prim_path))
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(str(usd_path.resolve()))
    apply_prim_local_pose(prim, position_xyz, rotation_xyzw, scale)


def spawn_generated_scene_layout(
    *,
    layout_spawn_specs: list[dict[str, Any]],
    room_usd_path: str,
    env_prim_paths: list[str],
    container_spawn_spec: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> None:
    from pxr import Sdf

    import omni.usd

    room_path = Path(room_usd_path)
    if not room_path.is_file():
        raise FileNotFoundError(f"Chemistry lab room USD not found: {room_path}")

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage available for Tianyi2 layout spawn.")

    room_usd = str(room_path.resolve())
    for _env_index, env_prim_path in enumerate(env_prim_paths):
        scene_root_path = arena_generated_scene_root(env_prim_path)
        room_root_path = arena_chemistry_lab_room_prim_path(env_prim_path=env_prim_path)
        grabable_root_path = f"{scene_root_path}/grabable_items"

        scene_prim = stage.GetPrimAtPath(scene_root_path)
        if not scene_prim or not scene_prim.IsValid():
            scene_prim = stage.DefinePrim(scene_root_path, "Xform")
        else:
            scene_prim.GetReferences().ClearReferences()

        room_prim = stage.GetPrimAtPath(room_root_path)
        if room_prim and room_prim.IsValid():
            stage.RemovePrim(Sdf.Path(room_root_path))
        room_prim = stage.DefinePrim(room_root_path, "Xform")
        room_prim.GetReferences().AddReference(room_usd)

        grabable_prim = stage.GetPrimAtPath(grabable_root_path)
        if not grabable_prim or not grabable_prim.IsValid():
            stage.DefinePrim(grabable_root_path, "Xform")

        if isinstance(container_spawn_spec, list):
            container_spawn_specs = container_spawn_spec
        elif container_spawn_spec is not None:
            container_spawn_specs = [container_spawn_spec]
        else:
            container_spawn_specs = []
        for spec in container_spawn_specs:
            instance_name = str(spec["instance_name"])
            container_prim_path = arena_layout_container_prim_path(instance_name, env_prim_path=env_prim_path)
            _spawn_usd_reference_at_path(
                stage,
                prim_path=container_prim_path,
                usd_path=Path(str(spec["usd_path"])),
                position_xyz=spec["position_xyz"],
                rotation_xyzw=spec["rotation_xyzw"],
                scale=spec.get("scale"),
            )

        for spec in layout_spawn_specs:
            instance_name = spec["instance_name"]
            item_prim_path = f"{grabable_root_path}/{instance_name}"
            _spawn_usd_reference_at_path(
                stage,
                prim_path=item_prim_path,
                usd_path=Path(str(spec["usd_path"])),
                position_xyz=spec["position_xyz"],
                rotation_xyzw=spec["rotation_xyzw"],
                scale=spec.get("scale"),
            )

        legacy_root = f"{env_prim_path.rstrip('/')}/{_TIANYI2_SCENE_GRABABLE_SUFFIX}"
        legacy_prim = stage.GetPrimAtPath(legacy_root)
        if legacy_prim and legacy_prim.IsValid():
            stage.RemovePrim(Sdf.Path(legacy_root))


def spawn_tianyi2_layout_from_json(
    env: Any,
    env_ids: Any,
    layout_spawn_specs: list[dict[str, Any]] | None = None,
    room_usd_path: str | None = None,
    container_spawn_spec: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> None:
    del env_ids
    if room_usd_path is None:
        return
    env_prim_paths = list(env.scene.env_prim_paths)
    spawn_generated_scene_layout(
        layout_spawn_specs=layout_spawn_specs or [],
        room_usd_path=room_usd_path,
        env_prim_paths=env_prim_paths,
        container_spawn_spec=container_spawn_spec,
    )


def _detect_articulation_root_suffix(usd_path: str) -> str | None:
    from pxr import Usd

    from isaaclab_arena.utils.usd_helpers import get_prim_depth, is_articulation_root

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        return None
    default_prim = stage.GetDefaultPrim()
    search_root = default_prim if default_prim else stage.GetPseudoRoot()
    base_path = str(search_root.GetPath()).rstrip("/")

    candidates: list[tuple[int, str]] = []
    for prim in Usd.PrimRange(search_root):
        if not is_articulation_root(prim):
            continue
        prim_path = str(prim.GetPath())
        if base_path and prim_path.startswith(base_path):
            suffix = prim_path[len(base_path) :]
        else:
            suffix = prim_path
        if suffix and not suffix.startswith("/"):
            suffix = f"/{suffix}"
        candidates.append((get_prim_depth(prim), suffix))

    if not candidates:
        return None
    min_depth = min(depth for depth, _ in candidates)
    at_min_depth = [suffix for depth, suffix in candidates if depth == min_depth]
    return at_min_depth[0] if at_min_depth else None


def _layout_articulation_cfg_addon(asset_cfg_addon: dict[str, Any] | None, usd_path: str) -> dict[str, Any]:
    from isaaclab_arena.assets.object_utils import EMPTY_ARTICULATION_INIT_STATE_CFG

    addon = dict(asset_cfg_addon or {})
    root = addon.get("articulation_root_prim_path")
    if isinstance(root, str) and root.startswith("/proto_asset_0"):
        stripped = root[len("/proto_asset_0") :]
        addon["articulation_root_prim_path"] = stripped if stripped else None
    elif not root:
        suffix = _detect_articulation_root_suffix(usd_path)
        if suffix:
            addon["articulation_root_prim_path"] = suffix
    addon.setdefault("init_state", EMPTY_ARTICULATION_INIT_STATE_CFG)
    return addon


class LayoutSceneObject(Asset):
    registry_name: str
    _inner: Any

    def __init__(
        self,
        *,
        instance_name: str,
        registry_name: str,
        usd_path: str,
        object_type: Any,
        initial_pose: Pose,
        scale: tuple[float, float, float],
        prim_path: str,
        asset_cfg_addon: dict[str, Any] | None = None,
    ):
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_base import ObjectType

        super().__init__(name=instance_name)
        self.registry_name = registry_name
        self._inner = Object(
            name=instance_name,
            prim_path=prim_path,
            usd_path=usd_path,
            object_type=object_type,
            initial_pose=initial_pose,
            scale=scale,
            asset_cfg_addon=asset_cfg_addon or {},
        )
        self._inner.disable_reset_pose()

        if object_type == ObjectType.RIGID:
            cfg = RigidObjectCfg(prim_path=prim_path, spawn=None, **(asset_cfg_addon or {}))
            self._inner.object_cfg = self._inner._add_initial_pose_to_cfg(cfg)
        elif object_type == ObjectType.ARTICULATION:
            cfg = ArticulationCfg(prim_path=prim_path, spawn=None, actuators={}, **(asset_cfg_addon or {}))
            self._inner.object_cfg = self._inner._add_initial_pose_to_cfg(cfg)
            from benchmark.utils.articulation_pose import root_body_reset_pose

            cfg.init_state.pos, cfg.init_state.rot = root_body_reset_pose(
                usd_path, cfg.articulation_root_prim_path,
                initial_pose.position_xyz, initial_pose.rotation_xyzw, scale,
            )
        elif object_type == ObjectType.BASE:
            cfg = AssetBaseCfg(prim_path=prim_path, spawn=None, **(asset_cfg_addon or {}))
            self._inner.object_cfg = self._inner._add_initial_pose_to_cfg(cfg)

    def get_prim_path(self) -> str:
        return self._inner.get_prim_path()

    @classmethod
    def from_layout_item(cls, asset_registry: Any, layout_item: SceneLayoutItem) -> LayoutSceneObject:
        del asset_registry
        metadata = get_asset_metadata(layout_item.registry_name)
        usd_path = str(metadata.usd_path)
        object_type = metadata.object_type
        asset_cfg_addon = dict(metadata.asset_cfg_addon)
        from isaaclab_arena.assets.object_base import ObjectType

        if object_type == ObjectType.ARTICULATION:
            asset_cfg_addon = _layout_articulation_cfg_addon(asset_cfg_addon, usd_path)
        return cls(
            instance_name=layout_item.instance_name,
            registry_name=layout_item.registry_name,
            usd_path=usd_path,
            object_type=object_type,
            initial_pose=Pose(
                position_xyz=layout_item.position_xyz,
                rotation_xyzw=layout_item.rotation_xyzw,
            ),
            scale=layout_item.scale,
            prim_path=layout_asset_prim_path_regex(layout_item.instance_name),
            asset_cfg_addon=asset_cfg_addon,
        )

    @classmethod
    def from_layout_container(
        cls,
        asset_registry: Any,
        container: SceneLayoutContainer,
        *,
        json_path: str | None = None,
    ) -> LayoutSceneObject:
        del asset_registry
        metadata = get_asset_metadata(container.registry_name, json_path=json_path)
        usd_path = str(metadata.usd_path)
        object_type = metadata.object_type
        return cls(
            instance_name=container.instance_name,
            registry_name=container.registry_name,
            usd_path=usd_path,
            object_type=object_type,
            initial_pose=Pose(
                position_xyz=container.position_xyz,
                rotation_xyzw=container.rotation_xyzw,
            ),
            scale=container.scale,
            prim_path=layout_container_prim_path_regex(container.instance_name),
            asset_cfg_addon=dict(metadata.asset_cfg_addon),
        )

    @classmethod
    def from_room_usd(cls, *, usd_path: str) -> LayoutSceneObject:
        from isaaclab_arena.assets.object_base import ObjectType

        return cls(
            instance_name=CHEMISTRY_LAB_ROOM_PRIM_NAME,
            registry_name="chemistry_lab_room",
            usd_path=usd_path,
            object_type=ObjectType.BASE,
            initial_pose=Pose.identity(),
            scale=(1.0, 1.0, 1.0),
            prim_path=layout_room_prim_path_regex(),
        )

    @property
    def prim_path(self) -> str:
        return self._inner.prim_path

    @property
    def usd_path(self) -> str:
        assert self._inner.usd_path is not None
        return self._inner.usd_path

    @property
    def object_type(self) -> Any:
        return self._inner.object_type

    @property
    def initial_pose(self) -> Pose | None:
        pose = self._inner.initial_pose
        return pose if isinstance(pose, Pose) else None

    @property
    def scale(self) -> tuple[float, float, float]:
        return self._inner.scale

    def get_object_cfg(self) -> tuple[str, Any]:
        return self._inner.get_object_cfg()

    def get_event_cfg(self) -> tuple[str, Any]:
        return self._inner.get_event_cfg()

    def get_object_pose(self, env: Any, is_relative: bool = True) -> Any:
        return self._inner.get_object_pose(env, is_relative=is_relative)


def build_scene_objects_from_layout(
    asset_registry: Any,
    layout_items: list[SceneLayoutItem],
    *,
    num_envs: int = 1,
) -> list[LayoutSceneObject]:
    del num_envs
    return [LayoutSceneObject.from_layout_item(asset_registry, layout_item) for layout_item in layout_items]


def collect_layout_object_states_from_env(
    env: Any,
    instance_names: list[str],
    *,
    env_prim_path: str,
) -> dict[str, Any]:
    import warp as wp

    unwrapped = env.unwrapped
    objects: dict[str, Any] = {}
    for name in instance_names:
        if name not in unwrapped.scene.keys():
            continue
        entity = unwrapped.scene[name]
        if not hasattr(entity, "data"):
            continue
        if hasattr(entity, "update"):
            entity.update(0.0)
        root_pos_w = wp.to_torch(entity.data.root_pos_w)
        root_quat_w = wp.to_torch(entity.data.root_quat_w)
        env_index = 0
        world_position = [float(v) for v in root_pos_w[env_index].tolist()]
        quat_xyzw = [float(v) for v in root_quat_w[env_index].tolist()]
        object_state: dict[str, Any] = {
            "name": name,
            "prim_path": arena_layout_asset_prim_path(name, env_prim_path=env_prim_path),
            "world_position": world_position,
            "world_quat_xyzw": quat_xyzw,
            "pose_source": "scene_entity",
        }
        objects[name] = object_state
        if hasattr(entity.data, "root_lin_vel_w"):
            lin_vel = wp.to_torch(entity.data.root_lin_vel_w)[env_index]
            object_state["world_lin_vel"] = [float(v) for v in lin_vel.tolist()]
        if hasattr(entity.data, "joint_pos"):
            joint_names = list(getattr(entity, "joint_names", getattr(entity.data, "joint_names", [])) or [])
            joint_pos = wp.to_torch(entity.data.joint_pos)
            if joint_names and joint_pos.ndim >= 2:
                object_state["joint_names"] = [str(joint_name) for joint_name in joint_names]
                object_state["joint_pos"] = [float(v) for v in joint_pos[env_index].tolist()]
                if hasattr(entity.data, "joint_vel"):
                    joint_vel = wp.to_torch(entity.data.joint_vel)
                    object_state["joint_vel"] = [float(v) for v in joint_vel[env_index].tolist()]
    return objects


def _orient_wxyz_to_xyzw(orient_wxyz: list[float]) -> tuple[float, float, float, float]:
    w, x, y, z = [float(value) for value in orient_wxyz]
    return (x, y, z, w)
