from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Tianyi2CollectionSceneSpec:
    name: str
    scene_root_dir: str
    default_scene_id: str
    task_description: str | None = None


TIANYI2_COLLECTION_BASE_SCENE_USD = "assets/usds/2_chemistry_lab_room/2_chemistry_lab_room.usd"

TIANYI2_COLLECTION_CONFIG: dict[str, Any] = {
    "view": {
        "left_eye": (-0.1, 0.7, 1.3),
        "left_target": (0.5, 0.0, 0.8),
        "right_eye": (-0.1, -0.7, 1.3),
        "right_target": (0.5, 0.0, 0.8),
    },
}

TIANYI2_COLLECTION_SCENE_SPECS: dict[str, Tianyi2CollectionSceneSpec] = {
    "TianYi2_Brainco2_task_01": Tianyi2CollectionSceneSpec(
        name="TianYi2_Brainco2_task_01",
        scene_root_dir="assets/usds/envs/Collected_101_0",
        default_scene_id="101_0",
        task_description="Right arm puts the paper cup into the basket",
    ),
    "TianYi2_Brainco2_task_02": Tianyi2CollectionSceneSpec(
        name="TianYi2_Brainco2_task_02",
        scene_root_dir="assets/usds/envs/Collected_102_0",
        default_scene_id="102_0",
        task_description="Rotate the pan handle, from 6 o'clock to 9 o'clock direction",
    ),
    "TianYi2_Brainco2_task_03": Tianyi2CollectionSceneSpec(
        name="TianYi2_Brainco2_task_03",
        scene_root_dir="assets/usds/envs/Collected_103_0",
        default_scene_id="103_0",
        task_description=(
            "Organize the desktop, use left and right robotic arms to put the industrial switch objects "
            "on the desktop into the basket"
        ),
    ),
    "TianYi2_Brainco2_task_04": Tianyi2CollectionSceneSpec(
        name="TianYi2_Brainco2_task_04",
        scene_root_dir="assets/usds/envs/Collected_104_0",
        default_scene_id="104_0",
        task_description=(
            "Right arm pulls out the shelf, left arm puts the button on the shelf, right arm pushes the shelf back"
        ),
    ),
}
