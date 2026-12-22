"""Compile frozen SOP text and protocol identity for deployed benchmark tasks."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import tomllib

from benchmark.sop_pipeline.deployed import load_deployed, option, sha, write


PROTOCOL_FILES = {
    "101-A": "cfg_balance_open_door.toml",
    "101-D": "cfg_balance_press_tare.toml",
    "109": "cfg_stirrer_activation.toml",
    "108-A": "cfg_grasp_flask_left.toml",
    "106-A": "cfg_pipette_liquid_transfer_task.toml",
    "101-B": "cfg_balance_place_boat.toml",
    "106-D": "cfg_pipette_liquid_transfer_task.toml",
    "106-B": "cfg_pipette_liquid_transfer_task.toml",
    "101": "cfg_electronic_balance_tare.toml",
    "106": "cfg_pipette_liquid_transfer_task.toml",
    "108": "cfg_pass_flask_with_both_hands.toml",
}


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _protocol_path(manifest: dict) -> Path | None:
    suffix = PROTOCOL_FILES.get(manifest["task_id"])
    if suffix is None:
        return None
    matches = sorted({Path(path) for path in manifest["resources"] if Path(path).name == suffix})
    if not matches:
        raise ValueError(f"deployed protocol is missing: {suffix}")
    roots = [Path(value).resolve() for value in manifest["job"].get("env", {}).get("PYTHONPATH", "").split(":") if value]
    for root in roots:
        selected = [path for path in matches if path.resolve().is_relative_to(root)]
        if selected:
            # Python imports from the first matching root. A root must not contain
            # two competing protocol files with the same basename.
            if len(selected) != 1:
                raise ValueError(f"ambiguous deployed protocol within {root}: {suffix}")
            return selected[0]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"protocol {suffix} is not attributable to PYTHONPATH precedence")


def compile_native_sop(bundle, out, *, sop_text: str | None = None) -> dict:
    """Freeze the exact native instruction and its already-deployed protocol."""
    manifest = load_deployed(bundle)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    argv = manifest["job"]["argv"]
    protocol_path = _protocol_path(manifest)
    steps: list[str] = []
    protocol = None
    if protocol_path is not None:
        protocol = tomllib.loads(protocol_path.read_text())
        steps = [step["name"] for step in protocol.get("protocol", {}).get("steps", [])]
        if not steps or len(steps) != len(set(steps)):
            raise ValueError("deployed protocol has missing or duplicate steps")
    if "--language_instruction" in argv:
        instruction = option(argv, "--language_instruction")
    elif protocol is not None and protocol.get("protocol", {}).get("description"):
        instruction = protocol["protocol"]["description"]
    else:
        raise ValueError("native task has no frozen instruction")
    supplied = instruction if sop_text is None else sop_text
    if not supplied.strip():
        raise ValueError("SOP text is empty")
    if _normalized(supplied) != _normalized(instruction):
        raise ValueError("SOP text differs from frozen native instruction")

    expected_step = manifest["job"].get("expected", {}).get("atomic_step")
    if expected_step is not None and protocol_path is not None and expected_step not in steps:
        raise ValueError(f"native atomic step {expected_step!r} is absent from deployed protocol")

    entry = Path(argv[1] if len(argv) > 1 and argv[1] == "-u" else argv[1])
    if entry.name == "-u":
        entry = Path(argv[2])
    contract = {
        "schema_version": "native-sop-v1",
        "task_id": manifest["task_id"],
        "bundle_manifest_sha256": sha(Path(bundle) / "manifest.json"),
        "instruction": instruction,
        "instruction_sha256": __import__("hashlib").sha256((instruction + "\n").encode()).hexdigest(),
        "status": (
            "verified_text_exact" if sop_text is not None
            else "verified_existing_protocol" if protocol_path is not None
            else "verified_native_entry"
        ),
        "expected_atomic_step": expected_step,
        "protocol_path": str(protocol_path) if protocol_path else None,
        "protocol_sha256": sha(protocol_path) if protocol_path else None,
        "protocol_steps": steps,
        "native_entry": str(entry),
        "native_entry_sha256": manifest["resources"].get(str(entry), sha(entry)),
        "binding_source": "unchanged_native_evaluator",
    }
    out.mkdir(parents=True)
    (out / "sop.txt").write_text(instruction + "\n")
    write(out / "contract.json", contract)
    return contract


def compile_suite(bundles, out, *, texts: dict[str, str] | None = None) -> dict:
    from benchmark.sop_pipeline.deployed import TASK_IDS

    bundles, out = Path(bundles), Path(out)
    if out.exists():
        raise FileExistsError(out)
    texts = texts or {}
    unknown = set(texts) - set(TASK_IDS)
    if unknown:
        raise ValueError(f"unknown SOP task ids: {sorted(unknown)}")
    report = {}
    for task in TASK_IDS:
        contract = compile_native_sop(
            bundles / task, out / task, sop_text=texts.get(task)
        )
        report[task] = {"status": contract["status"], "contract": str(out / task / "contract.json")}
    write(out / "coverage.json", report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("compile")
    one.add_argument("bundle", type=Path);one.add_argument("out", type=Path)
    one.add_argument("--sop", type=Path)
    suite = sub.add_parser("compile-suite")
    suite.add_argument("bundles", type=Path);suite.add_argument("out", type=Path)
    suite.add_argument("--texts", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compile":
        compile_native_sop(args.bundle, args.out, sop_text=args.sop.read_text() if args.sop else None)
    else:
        texts = json.loads(args.texts.read_text()) if args.texts else None
        compile_suite(args.bundles, args.out, texts=texts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

