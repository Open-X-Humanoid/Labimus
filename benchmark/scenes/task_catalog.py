from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from benchmark.configs.tianyi2_collection import Tianyi2CollectionSceneSpec, TIANYI2_COLLECTION_SCENE_SPECS
from benchmark.configs.tianyi2_robot import LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS
from benchmark.utils.paths import resolve_benchmark_path, resolve_repo_path


def _collection_task_json_path(task_path: str) -> Path:
    task_json_path = Path(task_path)
    if not task_json_path.is_absolute():
        if task_json_path.parts[:1] in (("assets",), ("benchmark",)):
            task_json_path = resolve_benchmark_path(task_json_path)
        else:
            task_json_path = resolve_repo_path(task_json_path)
    if not task_json_path.exists():
        raise FileNotFoundError(f"Tianyi2 collection task JSON not found: {task_json_path}")
    return task_json_path


def is_collection_task_json(task_path: str | None) -> bool:
    if not task_path:
        return False
    return Path(task_path).suffix.lower() == ".json"


def load_collection_task_json(task_path: str) -> dict[str, str | list[str]]:
    task_json_path = _collection_task_json_path(task_path)
    with task_json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Tianyi2 collection task JSON must contain an object mapping scene_id -> usd_path: {task_json_path}")
    return data


def get_collection_task_scene_ids(task_path: str) -> list[str]:
    return list(load_collection_task_json(task_path).keys())


def _normalize_collection_reference_usd_path(task_path: str, scene_value: str | list[str]) -> Path:
    usd_path = scene_value[0] if isinstance(scene_value, list) else scene_value
    if not isinstance(usd_path, str):
        raise ValueError(f"Invalid scene USD entry in collection task JSON: {scene_value!r}")
    usd_path_obj = Path(usd_path)
    if usd_path_obj.is_absolute():
        return resolve_benchmark_path(usd_path_obj)
    return (_collection_task_json_path(task_path).parent / usd_path_obj).resolve()


def resolve_collection_task_json_scene(task_path: str, scene_id: str) -> tuple[str, str, str]:
    from benchmark.scenes.layout import layout_json_path_from_reference_usd, load_scene_layout_json

    scenes_dict = load_collection_task_json(task_path)
    if scene_id not in scenes_dict:
        raise KeyError(f"Scene id '{scene_id}' is not present in collection task JSON: {task_path}")
    reference_usd_path = _normalize_collection_reference_usd_path(task_path, scenes_dict[scene_id])
    layout_json_path = layout_json_path_from_reference_usd(reference_usd_path)
    if not layout_json_path.exists():
        raise FileNotFoundError(
            f"Scene layout JSON not found for scene '{scene_id}': {layout_json_path}. "
            "Expected a JSON file with the same stem as the mapped USD path."
        )
    load_scene_layout_json(layout_json_path)
    return scene_id, str(reference_usd_path), str(layout_json_path)


def get_collection_task_json_metadata(task_path: str) -> tuple[str, str]:
    task_json_path = _collection_task_json_path(task_path)
    collector = task_json_path.stem.split("-")[0]
    stem_parts = task_json_path.stem.split("-", 1)
    description_seed = stem_parts[1] if len(stem_parts) > 1 else task_json_path.stem
    description = description_seed.replace("_", " ")
    return collector, description


def resolve_collection_scene_id(scene_spec: Tianyi2CollectionSceneSpec, scene_id: str | None = None) -> str:
    resolved_scene_id = scene_id or scene_spec.default_scene_id
    if resolved_scene_id is None:
        raise ValueError(f"Tianyi2 collection scene '{scene_spec.name}' does not define a default scene id.")
    return resolved_scene_id


def resolve_collection_scene_path(scene_spec: Tianyi2CollectionSceneSpec, scene_id: str | None = None) -> str:
    resolved_scene_id = resolve_collection_scene_id(scene_spec, scene_id)
    scene_root = resolve_benchmark_path(scene_spec.scene_root_dir)
    usd_path = scene_root / f"{resolved_scene_id}.usd"
    if not usd_path.exists():
        raise FileNotFoundError(f"Scene USD not found for collection scene '{scene_spec.name}': {usd_path}")
    return str(usd_path)


def resolve_benchmark_scene_path(
    scene_root_dir: str,
    *,
    scene_id: str | None = None,
    scene_path: str | None = None,
    task_name: str = "TianYi2",
) -> str:
    if scene_path:
        resolved_path = resolve_benchmark_path(scene_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Benchmark scene USD not found: {resolved_path}")
        return str(resolved_path)

    scene_root = resolve_benchmark_path(scene_root_dir)
    if not scene_root.exists():
        raise FileNotFoundError(f"Benchmark scene root not found for task '{task_name}': {scene_root}")

    if scene_id:
        usd_path = scene_root / f"{scene_id}.usd"
        if not usd_path.exists():
            raise FileNotFoundError(f"Benchmark scene USD not found for task '{task_name}': {usd_path}")
        return str(usd_path)

    candidate_paths = sorted(scene_root.glob("*.usd"))
    if candidate_paths:
        return str(random.choice(candidate_paths))

    raise FileNotFoundError(f"No benchmark USD files found under: {scene_root}")


def euler_deg_xyz_to_quat_xyzw(euler_deg: list[float] | tuple[float, float, float]) -> tuple[float, float, float, float]:
    import numpy as np
    from scipy.spatial.transform import Rotation as R

    quat = R.from_euler("xyz", np.asarray(euler_deg, dtype=float), degrees=True).as_quat(canonical=False)
    return cast(tuple[float, float, float, float], tuple(float(v) for v in quat.tolist()))


def load_collection_scene_spec(task_name: str | None) -> Tianyi2CollectionSceneSpec | None:
    if not task_name:
        return None
    if task_name not in TIANYI2_COLLECTION_SCENE_SPECS:
        supported = ", ".join(sorted(TIANYI2_COLLECTION_SCENE_SPECS))
        raise KeyError(f"Unknown Tianyi2 collection scene '{task_name}'. Supported scenes: {supported}")
    return TIANYI2_COLLECTION_SCENE_SPECS[task_name]


def build_command_from_arm_poses(
    left_arm_pose: Sequence[float] | None,
    right_arm_pose: Sequence[float] | None,
) -> dict[str, list[float]]:
    return {
        "left_arm": [float(v) for v in (left_arm_pose or [0.0] * len(LEFT_ARM_JOINTS))],
        "right_arm": [float(v) for v in (right_arm_pose or [0.0] * len(RIGHT_ARM_JOINTS))],
        "left_hand": [0.0] * len(LEFT_HAND_JOINTS),
        "right_hand": [0.0] * len(RIGHT_HAND_JOINTS),
    }


def interpolate_command(
    start_command: dict[str, list[float]],
    end_command: dict[str, list[float]],
    alpha: float,
) -> dict[str, list[float]]:
    return {
        key: [
            float((1.0 - alpha) * start_value + alpha * end_value)
            for start_value, end_value in zip(start_command[key], end_command[key], strict=True)
        ]
        for key in start_command
    }
