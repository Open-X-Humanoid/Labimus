"""Qwen-VL front-end for the frozen twelve-task SOP pipeline.

The model proposes a structured SOP; the native bundle remains authoritative for
the instruction, scene, detector and evaluation criteria.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from benchmark.sop_pipeline.deployed import TASK_IDS, sha, write
from benchmark.sop_pipeline.native_sop import _protocol_path, compile_native_sop


from benchmark.sop_pipeline.operations import (CANONICAL_OPERATION_TEMPLATES, OPERATION_CATALOG,
    WORKFLOW_OPERATION_SEQUENCES, build_operation_matching_prompt, validate_operation_plan)

SCHEMA_VERSION = "qwen-vl-sop-v1"
WORKFLOW_STAGE_IDS = {"101": ("101-A", "101-B", "101-C", "101-D", "101-E"),
                      "106": ("106-A", "106-B", "106-C", "106-D"),
                      "108": ("108-A", "108-B", "108-C")}
ATOMIC_TASK_IDS = ("101-A", "101-D", "109", "108-A", "103-A", "106-A", "101-B", "106-D", "106-B")
DEFAULT_QWEN_VL_MODEL = "Qwen3-VL-8B-Instruct"
REQUIRED_STEP_FIELDS = ("name", "action", "object", "detector", "weight", "tolerance", "prerequisites")


def _image_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_prompt(*, task_ids: tuple[str, ...] = TASK_IDS) -> str:
    return (
        "Parse the laboratory experiment into the Labimus structured SOP schema. "
        "Return JSON only. Choose exactly one task_id from: " + ", ".join(task_ids) + ". "
        "Use one typed step per operation with name, action, object, detector, weight, "
        "tolerance, and prerequisites. Do not invent evaluation criteria, scene IDs, "
        "robot settings, or success thresholds. The benchmark will bind those from "
        "the selected native task bundle."
    )


def build_workflow_prompt() -> str:
    """Prompt for the three workflow instances, with executable step detail."""
    return ("Parse the laboratory SOP into one of workflows 101, 106, or 108. Return JSON only. "
            "Split the workflow into its canonical stages and fine-grained atomic operations. "
            "For every operation include name, action, hand, object, target, description, "
            "prerequisites, and detector_hint. Preserve the canonical stage order. "
            "Do not invent weights, scene IDs, thresholds, or evaluation formulas; those are "
            "read from the native benchmark task cards.")


def validate_operation_matching(payload: dict) -> dict:
    """Validate model output produced from SOP text without requiring any user IDs."""
    return validate_operation_plan(payload)


def validate_workflow_sop(payload: dict) -> dict:
    """Validate the model's workflow decomposition before native binding."""
    if not isinstance(payload, dict) or payload.get("workflow_id") not in WORKFLOW_STAGE_IDS:
        raise ValueError("workflow_id must be one of 101, 106, 108")
    expected = WORKFLOW_STAGE_IDS[payload["workflow_id"]]
    stages = payload.get("stages")
    if not isinstance(stages, list) or tuple(x.get("stage_id") for x in stages) != expected:
        raise ValueError(f"workflow stages must exactly follow {expected}")
    normalized = []
    for stage in stages:
        operations = stage.get("operations")
        if not isinstance(operations, list) or not operations:
            raise ValueError(f"{stage['stage_id']} must contain operations")
        ops = []
        for index, operation in enumerate(operations):
            required = ("name", "action", "hand", "object", "target", "description",
                        "prerequisites", "detector_hint")
            missing = [key for key in required if key not in operation]
            if missing:
                raise ValueError(f"{stage['stage_id']} operation {index} missing {missing}")
            if not isinstance(operation["prerequisites"], list):
                raise ValueError("operation prerequisites must be a list")
            ops.append(dict(operation))
        normalized.append({"stage_id": stage["stage_id"], "operations": ops})
    return {"schema_version": "qwen-vl-workflow-v1", "workflow_id": payload["workflow_id"],
            "instruction": str(payload.get("instruction", "")), "stages": normalized,
            "model": payload.get("model"), "prompt_sha256": payload.get("prompt_sha256")}


def request_qwen_vl(endpoint: str, model: str, *, text: str = "", images=(), timeout: int = 120) -> dict:
    """Call an OpenAI-compatible local Qwen-VL server without adding dependencies."""
    content = [{"type": "text", "text": text or build_prompt()}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": _image_data_uri(Path(image))}})
    payload = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": content}],
               "response_format": {"type": "json_object"}}
    request = Request(endpoint, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content)
    return json.loads(content)


def request_local_qwen_vl(model_path, *, text: str = "", images=(), max_new_tokens: int = 2048) -> dict:
    """Run a local Qwen2.5-VL/Qwen3-VL checkpoint with local files only."""
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor
    model_path = str(Path(model_path).resolve())
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model_type = getattr(config, "model_type", "")
    if model_type == "qwen3_vl":
        try:
            from transformers import Qwen3VLForConditionalGeneration as Model
        except ImportError as exc:
            raise RuntimeError("installed transformers does not support this Qwen3-VL checkpoint") from exc
    elif model_type == "qwen2_5_vl":
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        except ImportError as exc:
            raise RuntimeError("installed transformers does not support this Qwen2.5-VL checkpoint") from exc
    else:
        raise ValueError(f"unsupported local vision-language checkpoint architecture: {model_type!r}")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = Model.from_pretrained(model_path, local_files_only=True, torch_dtype="auto",
                                  device_map="auto", trust_remote_code=True).eval()
    content = [{"type": "image", "image": str(Path(image).resolve())} for image in images]
    content.append({"type": "text", "text": text or build_prompt()})
    messages = [{"role": "user", "content": content}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    pil_images = [Image.open(image).convert("RGB") for image in images]
    inputs = processor(text=[rendered], images=pil_images or None, padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_length = inputs["input_ids"].shape[-1]
    response = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0]
    return json.loads(response)


def validate_structured_sop(payload: dict, *, task_ids: tuple[str, ...] = TASK_IDS) -> dict:
    if not isinstance(payload, dict) or payload.get("schema_version") not in (None, SCHEMA_VERSION):
        raise ValueError(f"expected {SCHEMA_VERSION} JSON object")
    task_id = payload.get("task_id")
    if task_id not in task_ids:
        raise ValueError(f"Qwen-VL selected unsupported task_id: {task_id!r}")
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Qwen-VL SOP must contain a non-empty steps list")
    normalized = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"SOP step {index} must be an object")
        missing = [field for field in REQUIRED_STEP_FIELDS if field not in step]
        if missing:
            raise ValueError(f"SOP step {index} missing fields: {missing}")
        if not isinstance(step["prerequisites"], list):
            raise ValueError(f"SOP step {index} prerequisites must be a list")
        try:
            weight = float(step["weight"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"SOP step {index} weight must be numeric") from exc
        if weight < 0:
            raise ValueError(f"SOP step {index} weight must be non-negative")
        normalized.append({**step, "weight": weight})
    total = sum(step["weight"] for step in normalized)
    if total <= 0:
        raise ValueError("SOP step weights must have a positive sum")
    return {"schema_version": SCHEMA_VERSION, "task_id": task_id,
            "instruction": str(payload.get("instruction", "")), "steps": normalized,
            "model": payload.get("model"), "prompt_sha256": payload.get("prompt_sha256")}


def legacy_protocol_to_structured(protocol: dict, *, task_id: str, instruction: str = "") -> dict:
    """Adapt the existing early TOML generator output to the typed SOP schema."""
    raw_steps = protocol.get("protocol", {}).get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError("legacy protocol has no protocol.steps")
    steps = []
    for step in raw_steps:
        if not isinstance(step, dict):
            raise ValueError("legacy protocol step must be an object")
        steps.append({
            "name": step.get("name"), "action": step.get("action_type", ""),
            "object": step.get("object_id", ""), "detector": step.get("check_method", ""),
            "weight": step.get("weight", 0), "tolerance": step.get("tolerance"),
            "prerequisites": step.get("preconditions", []),
        })
    return {"schema_version": SCHEMA_VERSION, "task_id": task_id,
            "instruction": instruction, "steps": steps,
            "legacy_protocol_sha256": hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()}


def validate_native_binding(payload: dict, bundle) -> dict:
    """Ensure model steps name only detectors already present in the native bundle."""
    manifest = json.loads((Path(bundle) / "manifest.json").read_text())
    if payload.get("task_id") != manifest.get("task_id"):
        raise ValueError("Qwen-VL task_id does not match selected native bundle")
    protocol_path = _protocol_path(manifest)
    if protocol_path is not None:
        protocol = json.loads(json.dumps(__import__("tomllib").loads(protocol_path.read_text())))
        allowed = {step.get("name") for step in protocol.get("protocol", {}).get("steps", [])}
        unknown = [step["name"] for step in payload["steps"] if step["name"] not in allowed]
        if unknown:
            raise ValueError(f"Qwen-VL emitted steps absent from native protocol: {unknown}")
    return payload


def compile_qwen_sop(bundle, out, structured_sop: dict, *, prompt: str | None = None) -> dict:
    """Bind model output to a native bundle; native text and metrics stay authoritative."""
    bundle, out = Path(bundle), Path(out)
    parsed = validate_structured_sop(structured_sop)
    validate_native_binding(parsed, bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    contract = compile_native_sop(bundle, out, sop_text=None)
    model_path = out / "qwen_vl_sop.json"
    write(model_path, parsed)
    contract["qwen_vl"] = {
        "schema_version": SCHEMA_VERSION,
        "structured_sop_sha256": sha(model_path),
        "prompt_sha256": hashlib.sha256((prompt or build_prompt()).encode()).hexdigest(),
        "binding": "model_output_is_proposal_native_bundle_is_authoritative",
    }
    write(out / "contract.json", contract)
    return contract


def compile_qwen_workflow_sop(workflow_sop: dict, out, *, native_stage_contracts=None,
                              prompt: str | None = None) -> dict:
    """Materialize a 101/106/108 decomposition for downstream collection.

    Native stage contracts are optional here so authoring can be tested offline. When
    supplied, their weights and scene/evaluation fields are copied into the compiled
    workflow; the model never provides those authoritative values.
    """
    parsed = validate_workflow_sop(workflow_sop)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stages = []
    native_stage_contracts = native_stage_contracts or {}
    for stage in parsed["stages"]:
        native = native_stage_contracts.get(stage["stage_id"], {})
        row = {"stage_id": stage["stage_id"], "operations": stage["operations"]}
        for key in ("weight", "scene_id", "initial_state", "detectors", "acceptance"):
            if key in native:
                row[key] = native[key]
        stages.append(row)
    compiled = {**parsed, "stages": stages,
                "binding": "workflow_model_decomposition_native_stage_cards_authoritative",
                "prompt_sha256": hashlib.sha256((prompt or build_workflow_prompt()).encode()).hexdigest()}
    write(out / "qwen_vl_workflow.json", compiled)
    write(out / "workflow_plan.json", {"workflow_id": parsed["workflow_id"], "stages": stages,
                                       "source": "qwen_vl_workflow.json"})
    return compiled


def compile_operation_match(payload: dict, out, *, native_bindings=None, prompt: str | None = None) -> dict:
    """Compile user-only SOP matching output and attach authoritative native bindings."""
    parsed = validate_operation_plan(payload)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not isinstance(native_bindings, dict) or not native_bindings:
        raise ValueError("authoritative native binding table is required")
    operations = []
    for operation in parsed["operations"]:
        row = dict(operation)
        binding = native_bindings.get(operation["canonical_action"])
        if not isinstance(binding, dict):
            raise ValueError(f"missing native binding for {operation['canonical_action']}")
        row.update({key: binding[key] for key in ("task_id", "stage_id", "scene_id", "native_steps",
                                                   "detectors", "weights", "tolerances", "scored", "stage_evidence",
                                                   "acceptance") if key in binding})
        operations.append(row)
    compiled = {**parsed, "operations": operations,
                "binding": "model_match_native_binding_authoritative",
                "prompt_sha256": hashlib.sha256((prompt or build_operation_matching_prompt()).encode()).hexdigest()}
    write(out / "qwen_vl_operation_match.json", compiled)
    return compiled


def build_native_operation_bindings(bundle, operation_plan: dict) -> dict:
    """Resolve operation catalog entries against the selected deployed protocol."""
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    task_id = operation_plan["matched_task_id"]
    if manifest.get("task_id") != task_id:
        raise ValueError("matched workflow does not match deployed bundle")
    protocol_path = _protocol_path(manifest)
    if protocol_path is None:
        raise ValueError("matched workflow has no native protocol")
    import tomllib
    protocol = tomllib.loads(protocol_path.read_text())
    native_steps = {step["name"]: step for step in protocol.get("protocol", {}).get("steps", [])}
    scene_id = manifest["job"].get("expected", {}).get("scene_id")
    bindings = {}
    for operation in operation_plan["operations"]:
        action = operation["canonical_action"]
        names = OPERATION_CATALOG[action]["native_steps"]
        missing = [name for name in names if name not in native_steps]
        if missing:
            raise ValueError(f"native protocol lacks operation steps for {action}: {missing}")
        rows = [native_steps[name] for name in names]
        bindings[action] = {
            "task_id": task_id,
            "scene_id": scene_id,
            "native_steps": rows,
            "detectors": [row.get("check_method") for row in rows],
            "weights": [row.get("weight") for row in rows],
            "tolerances": [{key: row[key] for key in ("threshold", "threshold_high", "inside_tolerance",
                                                        "precision_threshold", "hold_seconds", "release_clearance")
                            if key in row} for row in rows],
            "scored": bool(rows) or task_id == "108",
            "stage_evidence": ({"protocol": "108_continuous_abc_support10mm_v6",
                                "stage": {"grasp_flask_left": "A", "handover_flask": "B", "place_flask_right": "C"}[action],
                                "source": "native_abc_tracker", "requires_runtime_evidence": True}
                               if task_id == "108" else None),
        }
    return {"protocol_path": str(protocol_path), "protocol_sha256": sha(protocol_path), "bindings": bindings}


def compile_user_sop(bundles_root, out, payload: dict, *, prompt: str, model: str,
                     images=(), bundle_override=None) -> dict:
    """Compile a model operation plan into the native SOP and collection pipeline."""
    parsed = validate_operation_plan(payload)
    bundles_root, out = Path(bundles_root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    bundle = Path(bundle_override) if bundle_override is not None else bundles_root / parsed["matched_task_id"]
    binding_result = build_native_operation_bindings(bundle, parsed)
    out.mkdir(parents=True)
    write(out / "raw_model_response.json", payload)
    compiled = compile_operation_match(parsed, out / "operation_match",
                                       native_bindings=binding_result["bindings"], prompt=prompt)
    native_sop_dir = out / "native_sop"
    contract = compile_native_sop(bundle, native_sop_dir, sop_text=None)
    contract["user_sop"] = {
        "instruction": parsed["instruction"],
        "operation_match_sha256": sha(out / "operation_match" / "qwen_vl_operation_match.json"),
        "model": model,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "images": [{"path": str(Path(path).resolve()), "sha256": sha(path)} for path in images],
    }
    write(native_sop_dir / "contract.json", contract)
    protocol_path = Path(binding_result["protocol_path"])
    shutil.copyfile(protocol_path, out / "protocol.toml")
    readable = [parsed["instruction"], ""]
    for index, operation in enumerate(compiled["operations"], 1):
        readable.append(f"{index}. {OPERATION_CATALOG[operation['canonical_action']]['label_zh']} ({operation['hand']})")
    (out / "sop.txt").write_text("\n".join(readable).rstrip() + "\n")
    from benchmark.sop_pipeline.native_collection import compile_native_collection
    collection = compile_native_collection(bundle, native_sop_dir, out / "collection")
    validation = {
        "schema_version": "qwen-vl-pipeline-validation-v1", "status": "compiled",
        "task_id": parsed["matched_task_id"], "operation_count": len(parsed["operations"]),
        "unsupported": parsed["unsupported"], "native_protocol_sha256": binding_result["protocol_sha256"],
        "bundle_manifest_sha256": sha(bundle / "manifest.json"),
        "collection_plan_sha256": sha(out / "collection" / "plan.json"),
    }
    write(out / "validation.json", validation)
    write(out / "pipeline.json", {
        "schema_version": "qwen-vl-sop-pipeline-v1", "status": "ready_for_execution",
        "task_id": parsed["matched_task_id"], "bundle": str(bundle.resolve()),
        "sop": str((out / "sop.txt").resolve()), "protocol": str((out / "protocol.toml").resolve()),
        "native_sop": str(native_sop_dir.resolve()), "collection": collection,
    })
    return validation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path); parser.add_argument("out", type=Path)
    parser.add_argument("--sop-json", type=Path)
    parser.add_argument("--match-operations", action="store_true")
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--endpoint"); parser.add_argument("--model", default=DEFAULT_QWEN_VL_MODEL)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--text", default=""); parser.add_argument("--image", action="append", default=[])
    args = parser.parse_args(argv)
    user_text = args.text_file.read_text() if args.text_file else args.text
    prompt = build_operation_matching_prompt() if args.match_operations else build_prompt()
    if args.sop_json:
        payload = json.loads(args.sop_json.read_text())
    elif args.model_path:
        payload = request_local_qwen_vl(args.model_path, text=(prompt + "\nUSER SOP:\n" + user_text), images=args.image)
    elif args.endpoint:
        payload = request_qwen_vl(args.endpoint, args.model, text=(prompt + "\nUSER SOP:\n" + user_text), images=args.image)
    else:
        parser.error("provide --sop-json or --endpoint")
    if args.match_operations:
        payload.setdefault("instruction", user_text)
        print(json.dumps(compile_user_sop(args.bundle, args.out, payload, prompt=prompt,
                                          model=args.model, images=args.image), ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(compile_qwen_sop(args.bundle, args.out, payload), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
