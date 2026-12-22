"""Paper checkpoint progress from the native per-episode stage evidence."""

import json
from pathlib import Path


def checkpoint_progress(procedure, events):
    path = Path(__file__).resolve().parents[1] / "configs/paper_cvpr2027/continuous_scoring.json"
    contract = json.loads(path.read_text())["procedures"][procedure]
    passed = {event["name"]: event["completed"] for event in events}
    groups = {
        "grasp": ("grasp_pipette",),
        "aspirate": ("pipette_at_bottle", "press_button_aspirate"),
        "dispense": ("pipette_at_funnel", "press_button_dispense"),
        "return": ("place_pipette_back",),
    } if procedure == "06" else {}
    checkpoints = {}
    cumulative = True
    for name in contract["weights"]:
        evidence = [passed[step] for step in groups.get(name, (name,))]
        cumulative = cumulative and all(evidence)
        checkpoints[name] = cumulative
    contributions = {name: weight if checkpoints[name] else 0.0
                     for name, weight in contract["weights"].items()}
    return checkpoints, contributions
