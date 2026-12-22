"""Model-independent operation catalog and validation."""
import json

ATOMIC_TASK_IDS = ("101-A", "101-D", "109", "108-A", "103-A", "106-A", "101-B", "106-D", "106-B")
CANONICAL_OPERATION_TEMPLATES = {
    "balance_preparation": ["balance_open", "place_weighing_boat", "balance_close",
                             "balance_tare", "balance_open"],
    "pipette_transfer": ["grasp_pipette", "aspirate_liquid", "dispense_liquid", "place_pipette"],
    "bimanual_flask_handover": ["grasp_flask_left", "handover_flask", "place_flask_right"],
}
OPERATION_CATALOG = {
    "balance_open": {"label_zh": "天平开门", "action": "open_door", "hand": "right",
                     "object": "electronic_balance_door_right", "target": "balance",
                     "native_task": "101", "native_steps": ["open_balance_door"]},
    "place_weighing_boat": {"label_zh": "放置称量舟", "action": "place", "hand": "right",
                            "object": "weighing_pan", "target": "balance_center",
                            "native_task": "101", "native_steps": ["place_weigh_boat"]},
    "balance_close": {"label_zh": "天平关门", "action": "close_door", "hand": "right",
                      "object": "electronic_balance_door_right", "target": "balance",
                      "native_task": "101", "native_steps": ["close_balance_door"]},
    "balance_tare": {"label_zh": "天平去皮", "action": "press", "hand": "right",
                     "object": "tare_button", "target": "balance",
                     "native_task": "101", "native_steps": ["press_tare"]},
    "balance_reopen": {"label_zh": "天平再次开门", "action": "open_door", "hand": "right",
                       "object": "electronic_balance_door_right", "target": "balance",
                       "native_task": "101", "native_steps": ["open_balance_door_2"]},
    "grasp_pipette": {"label_zh": "抓取移液枪", "action": "grasp", "hand": "right",
                      "object": "pipette_gun", "target": "reagent_bottle",
                      "native_task": "106", "native_steps": ["grasp_pipette"]},
    "aspirate_liquid": {"label_zh": "吸液", "action": "aspirate", "hand": "right",
                        "object": "pipette_gun", "target": "reagent_bottle",
                        "native_task": "106", "native_steps": ["pipette_at_bottle", "press_button_aspirate"]},
    "dispense_liquid": {"label_zh": "排液", "action": "dispense", "hand": "right",
                        "object": "pipette_gun", "target": "funnel_mouth",
                        "native_task": "106", "native_steps": ["pipette_at_funnel", "press_button_dispense"]},
    "place_pipette": {"label_zh": "放回移液枪", "action": "place", "hand": "right",
                      "object": "pipette_gun", "target": "pipette_stand",
                      "native_task": "106", "native_steps": ["place_pipette_back"]},
    "grasp_flask_left": {"label_zh": "左手抓取圆底烧瓶", "action": "grasp", "hand": "left",
                         "object": "round_bottom_flask", "target": "flask",
                         "native_task": "108", "native_steps": ["grasp_flask_left"]},
    "handover_flask": {"label_zh": "双臂空中交接", "action": "handover", "hand": "both",
                       "object": "round_bottom_flask", "target": "right_hand",
                       "native_task": "108", "native_steps": []},
    "place_flask_right": {"label_zh": "右手放置圆底烧瓶", "action": "place", "hand": "right",
                          "object": "round_bottom_flask", "target": "heating_device",
                          "native_task": "108", "native_steps": ["place_flask"]},
}
WORKFLOW_OPERATION_SEQUENCES = {
    "101": ("balance_open", "place_weighing_boat", "balance_close", "balance_tare", "balance_reopen"),
    "106": ("grasp_pipette", "aspirate_liquid", "dispense_liquid", "place_pipette"),
    "108": ("grasp_flask_left", "handover_flask", "place_flask_right"),
}
def build_operation_matching_prompt(*, atomic_task_ids: tuple[str, ...] = ATOMIC_TASK_IDS) -> str:
    """Prompt for user-only SOP input; IDs are inferred internally."""
    catalog = json.dumps(OPERATION_CATALOG, ensure_ascii=False, indent=2)
    return ("Convert the user's laboratory SOP into fine-grained executable operations. "
            "The user will not provide task or stage IDs. Match the SOP to the closest "
            "canonical operation template below and preserve the stated order. Return JSON "
            "only with instruction and operations[]. Each operation must contain a unique step_id, "
            "canonical_action, source_text, and prerequisites referencing earlier step_id values. "
            "Use only canonical_action values from the catalog. Do not invent weights, "
            "scenes, thresholds, or evaluation formulas; those are filled by the native "
            "benchmark after matching. The available atomic benchmark task IDs are: "
            + ", ".join(atomic_task_ids) + ". The catalog also includes implemented workflow-only "
            "operations. Operation catalog:\n" + catalog)


def validate_operation_plan(payload: dict, *, require_known_workflow: bool = True) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("operations"), list) or not payload["operations"]:
        raise ValueError("matched SOP must contain non-empty operations[]")
    if payload.get("unsupported") or payload.get("unsupported_operations") or payload.get("ambiguities"):
        raise ValueError("unresolved unsupported operations or ambiguities")
    operations, ids = [], []
    for index, operation in enumerate(payload["operations"]):
        if not isinstance(operation, dict):
            raise ValueError(f"operation {index} must be an object")
        missing = [key for key in ("step_id", "canonical_action", "source_text", "prerequisites") if key not in operation]
        if missing:
            raise ValueError(f"operation {index} missing {missing}")
        step_id = operation["step_id"]
        if not isinstance(step_id, str) or not step_id or step_id in ids:
            raise ValueError("operation step_id values must be unique non-empty strings")
        action = operation["canonical_action"]
        if action not in OPERATION_CATALOG:
            raise ValueError(f"unsupported canonical action: {action}")
        prerequisites = operation["prerequisites"]
        if not isinstance(prerequisites, list) or not all(isinstance(item, str) for item in prerequisites):
            raise ValueError("operation prerequisites must be a list of step IDs")
        ids.append(step_id)
        authoritative = OPERATION_CATALOG[action]
        defaults = []
        for key in ("action", "hand", "object", "target"):
            if key in operation and operation[key] is not None:
                if operation[key] != authoritative[key]:
                    raise ValueError(f"explicit {key} conflict for {step_id}: {operation[key]!r}")
            else:
                defaults.append(key)
        if not isinstance(operation["source_text"], str) or not operation["source_text"].strip():
            raise ValueError("source_text must be non-empty")
        operations.append({**operation, "defaulted_fields": operation.get("defaulted_fields", defaults), **{key: authoritative[key] for key in
                          ("action", "hand", "object", "target", "native_task", "native_steps")}})
    known = set(ids)
    for operation in operations:
        unknown = set(operation["prerequisites"]) - known
        if unknown:
            raise ValueError(f"unknown prerequisite step IDs: {sorted(unknown)}")
    graph = {operation["step_id"]: operation["prerequisites"] for operation in operations}
    visiting, visited = set(), set()
    def visit(node):
        if node in visiting:
            raise ValueError("operation prerequisite cycle")
        if node in visited:
            return
        visiting.add(node)
        for parent in graph[node]: visit(parent)
        visiting.remove(node); visited.add(node)
    for node in graph: visit(node)
    positions = {sid: i for i, sid in enumerate(ids)}
    for op in operations:
        if any(positions[parent] >= positions[op["step_id"]] for parent in op["prerequisites"]):
            raise ValueError("prerequisites must reference earlier steps")
    sequence = tuple(operation["canonical_action"] for operation in operations)
    matches = [task for task, expected in WORKFLOW_OPERATION_SEQUENCES.items() if sequence == expected]
    if require_known_workflow and len(matches) != 1:
        raise ValueError("operation sequence does not exactly match a supported executable workflow")
    return {"schema_version": "sop-operation-match-v2", "instruction": str(payload.get("instruction", "")),
            "operations": operations, "matched_task_id": matches[0] if matches else None,
            "unsupported": list(payload.get("unsupported", [])), "model": payload.get("model")}

