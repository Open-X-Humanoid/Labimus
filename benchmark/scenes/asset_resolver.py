from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmark.utils.paths import resolve_benchmark_path
from isaaclab_arena.assets.object_base import ObjectType
from isaaclab_arena.assets.object_utils import detect_object_type

_CHEMISTRY_ITEM_ROOTS = (
    "assets/usds/chemistry_lab_items",
    "assets/usds/scenes_of_data_collection/Embodied_AI/Object_assets/Object_assets_v1/chemistry_lab_items",
)
_OBJECT_TYPE_OVERRIDES = {
    # Keep these in sync with isaaclab_arena/assets/object_library.py without importing the registry.
    "electronic_balance_Weighing":ObjectType.ARTICULATION,
    # "electronic_balance_tare":ObjectType.ARTICULATION,
    "fume_hood_001_T1": ObjectType.BASE, 
    "weighingpan_001_T1": ObjectType.RIGID,
    "triangular_funnel": ObjectType.RIGID,
    "round-bottom_flask100ml": ObjectType.RIGID,
    "model_cap_0":ObjectType.RIGID,
    "model_lab_bench_0":ObjectType.RIGID,
    "spoon_standing_006_T1":ObjectType.RIGID,
    "model_bottle_0":ObjectType.RIGID,
    "Bottle1_body":ObjectType.RIGID,
    "Bottle1_lid":ObjectType.RIGID,
    "model_Heatingdevice_69323": ObjectType.ARTICULATION,
    # 109 把加热台和圆底烧瓶合并成了一个 articulation:液体/粉末/磁子挂在可转的 knob 刚体上,
    # 玻璃瓶体(body/E_body_32)用 FixedJoint 焊死在加热台上不动,按下电机按钮后由
    # collection/runtime_behaviors/stirrer.py 给 knob 的 RevoluteJoint 设速度目标带着三者一起转。
    # 旧的 model_Heatingdevice_69323 保留给还没迁移的场景用。
    "flask_heatingdevice_screen": ObjectType.ARTICULATION,
    "model_iron_stand_0": ObjectType.RIGID,
    "model_triangular_funnel_0": ObjectType.RIGID,
    "model_Micropipette01_69323": ObjectType.ARTICULATION,
    "blue_pipette_C": ObjectType.ARTICULATION,
    "flask_C_dispense": ObjectType.RIGID,
    "flask_eval_transfer": ObjectType.RIGID,
    "cap_flask100ml_magnetic_powder_liquid_and_funnel": ObjectType.RIGID,
    "beaker50ml_and_spoon": ObjectType.RIGID,
    "brown_bottle_body": ObjectType.RIGID,
    "brown_bottle_lid": ObjectType.RIGID,
    "cap_and_100ml_pear_flask_with_magnetic_bar": ObjectType.RIGID,
    "cap_and_flask100ml_with_magnetic_power_liquid":ObjectType.RIGID,
    "cap_flask100ml_magnetic_and_funnel": ObjectType.RIGID,
    "cap_flask100ml_magnetic_powder_and_funnel": ObjectType.RIGID,
    "electronic_balance_open_Weighing": ObjectType.ARTICULATION,
    "flask100ml_magnetic_powder_and_funnel": ObjectType.RIGID,
    "iron_stand_and_funnel": ObjectType.RIGID,
    "pipette_base": ObjectType.RIGID,
    "flask100ml_magnetic_powder_liquid": ObjectType.RIGID,
    "blue_pipette": ObjectType.ARTICULATION,
    "blue_pipette_and_base": ObjectType.RIGID,
}


@dataclass(frozen=True)
class BenchmarkAssetMetadata:
    registry_name: str
    usd_path: Path
    object_type: ObjectType
    asset_cfg_addon: dict[str, Any] = field(default_factory=dict)


def _candidate_paths_from_json_path(json_path: str | None) -> list[Path]:
    if not isinstance(json_path, str) or not json_path.strip():
        return []

    candidates: list[Path] = []
    path_obj = Path(json_path)
    if path_obj.is_file():
        candidates.append(path_obj.resolve())

    normalized = json_path.replace("\\", "/")
    marker = "chemistry_lab_items/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
        candidates.extend(
            [
                resolve_benchmark_path(f"assets/usds/chemistry_lab_items/{relative}"),
                resolve_benchmark_path(
                    "assets/usds/scenes_of_data_collection/Embodied_AI/Object_assets/Object_assets_v1/"
                    f"chemistry_lab_items/{relative}"
                ),
            ]
        )
    return candidates


def _candidate_paths_from_registry_name(registry_name: str) -> list[Path]:
    directory_names = [registry_name]
    if registry_name.startswith("model_"):
        normalized = registry_name.removeprefix("model_")
        if "_" in normalized:
            normalized = normalized.rsplit("_", 1)[0]
        directory_names.append(normalized)

    candidates: list[Path] = []
    for root in _CHEMISTRY_ITEM_ROOTS:
        root_path = resolve_benchmark_path(root)
        for directory_name in dict.fromkeys(directory_names):
            candidates.append(root_path / directory_name / f"{registry_name}.usd")
            candidates.append(root_path / directory_name / f"{directory_name}.usd")
        if root_path.is_dir():
            candidates.extend(root_path.glob(f"*/{registry_name}.usd"))
    return candidates


def resolve_asset_usd_path(registry_name: str, json_path: str | None = None) -> Path:
    for candidate in [*_candidate_paths_from_json_path(json_path), *_candidate_paths_from_registry_name(registry_name)]:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve benchmark USD for layout asset {registry_name!r}. "
        "Expected a valid JSON path or assets/usds/chemistry_lab_items/{name}/{name}.usd."
    )


def get_asset_metadata(registry_name: str, json_path: str | None = None) -> BenchmarkAssetMetadata:
    usd_path = resolve_asset_usd_path(registry_name, json_path=json_path)
    object_type = _OBJECT_TYPE_OVERRIDES.get(registry_name)
    if object_type is None:
        object_type = detect_object_type(usd_path=str(usd_path))
    return BenchmarkAssetMetadata(
        registry_name=registry_name,
        usd_path=usd_path,
        object_type=object_type,
    )
