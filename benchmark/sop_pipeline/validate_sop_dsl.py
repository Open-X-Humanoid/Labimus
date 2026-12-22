#!/usr/bin/env python3
"""Offline validator for SOP-DSL (Protocol Spec TOML files).

Checks:
  1. TOML syntax
  2. ProtocolParser structural validity (required fields, weight sum)
  3. prim path existence in prim_library.json for every object_id
  4. Ordering references point to real step names

Usage:
    python3 scripts/validate_sop_dsl.py common/protocol_config/cfg_my_task.toml
    python3 scripts/validate_sop_dsl.py common/protocol_config/  # batch-validate dir
"""

import argparse
import json
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.evaluation.sop.protocol_parser import ProtocolParser

_PRIM_LIB_PATH = Path(__file__).parent.parent / "common" / "utils" / "prim_library.json"


def _load_prim_library() -> dict:
    if not _PRIM_LIB_PATH.exists():
        return {}
    with open(_PRIM_LIB_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def validate_file(toml_path: Path, prim_lib: dict) -> list[str]:
    errors = []

    # 1. TOML syntax
    try:
        import tomli
        with open(toml_path, "rb") as f:
            config = tomli.load(f)
    except Exception as e:
        return [f"TOML syntax error: {e}"]

    # 2. Structural validity via ProtocolParser
    try:
        spec = ProtocolParser.parse(config)
        struct_errors = ProtocolParser.validate(spec)
        errors.extend(struct_errors)
    except Exception as e:
        errors.append(f"ProtocolParser error: {e}")
        return errors

    # 3. prim library check
    step_names = {s.name for s in spec.steps}
    for step in spec.steps:
        obj_id = step.object_id
        if obj_id:
            if obj_id not in prim_lib:
                errors.append(
                    f"step '{step.name}': object_id '{obj_id}' not found in prim_library.json"
                )
        # check_prim must be non-empty if object_id is set and prim_lib has it
        if obj_id and obj_id in prim_lib and not step.check_prim:
            errors.append(
                f"step '{step.name}': check_prim is empty but object_id '{obj_id}' exists in prim_library"
                " — run sop_pipeline.py to bind prims"
            )

    # 4. Ordering references
    if spec.ordering:
        for step_name in spec.ordering.get("required_sequence", []):
            if step_name not in step_names:
                errors.append(f"ordering.required_sequence references unknown step '{step_name}'")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SOP-DSL Protocol Spec TOML files")
    parser.add_argument("targets", nargs="+", help="TOML file(s) or directory to validate")
    parser.add_argument("--no-prim-check", action="store_true",
                        help="Skip prim_library check")
    args = parser.parse_args()

    prim_lib = {} if args.no_prim_check else _load_prim_library()
    if not args.no_prim_check and not prim_lib:
        print(f"[WARN] prim_library.json not found at {_PRIM_LIB_PATH}, skipping prim checks")

    paths: list[Path] = []
    for t in args.targets:
        p = Path(t)
        if p.is_dir():
            paths.extend(sorted(p.glob("cfg_*.toml")))
        else:
            paths.append(p)

    if not paths:
        print("No TOML files found.")
        return 0

    total = len(paths)
    failed = 0
    for path in paths:
        errors = validate_file(path, prim_lib)
        if errors:
            failed += 1
            print(f"\n[FAIL] {path.name}")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"[OK]   {path.name}")

    print(f"\n{'─'*50}")
    print(f"Total: {total}  Passed: {total - failed}  Failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
