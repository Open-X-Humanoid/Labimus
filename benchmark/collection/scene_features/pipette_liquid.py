"""Collection and evaluation USD variants for task 106."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

TASK_NAME = "pipette_liquid_transfer_task"
TASK_CATALOG = "106-pipette_liquid_transfer_task"
PIPETTE_ASSET = "blue_pipette"
FLASK_ASSET = "cap_flask100ml_magnetic_powder_and_funnel"
SUBTASK_ASSETS = {
    "B": {PIPETTE_ASSET: "blue_pipette_C"},
    "C": {PIPETTE_ASSET: "blue_pipette_C", FLASK_ASSET: "flask_C_dispense"},
    "D": {FLASK_ASSET: "cap_flask100ml_magnetic_powder_liquid_and_funnel"},
}


def select_pipette_liquid_assets(items: list[Any], args: Any) -> list[Any]:
    """Replace asset identities before BOTH spawn specs and scene entities are built.

    Instance names, transforms and scales stay unchanged, so B's archived root
    poses/joint names still apply. B/C share a pipette; A and D keep the original.
    """
    task_name = getattr(args, "collection_task_name", None)
    catalog = Path(str(getattr(args, "task", ""))).stem
    if task_name != TASK_NAME and catalog != TASK_CATALOG:
        return items
    subtask = str(getattr(args, "subtask_id", "") or "").strip().upper()
    replacements = (
        {PIPETTE_ASSET: "blue_pipette_C", FLASK_ASSET: "flask_eval_transfer"}
        if getattr(args, "evaluation_pipette_liquid", False)
        else SUBTASK_ASSETS.get(subtask)
    )
    if replacements is None:
        return items
    for original in replacements:
        matches = [item for item in items if item.registry_name == original]
        if len(matches) != 1:
            raise ValueError(f"106 {subtask}: expected one {original}, found {len(matches)}")
    return [replace(item, registry_name=replacements.get(item.registry_name, item.registry_name)) for item in items]
