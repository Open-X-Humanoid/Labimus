"""Common, strict metadata and file-integrity contract for Labimus checkpoints."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = (
    "model_family", "source_revision", "joint_names", "camera_names",
    "action_mode", "joint_unit", "control_frequency_hz", "action_horizon",
    "precision", "normalization",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_metadata(metadata: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_FIELDS if key not in metadata]
    if missing:
        raise ValueError(f"checkpoint manifest missing fields: {missing}")
    if not isinstance(metadata["model_family"], str) or not metadata["model_family"].strip():
        raise ValueError("model_family must be a nonempty string")
    if not isinstance(metadata["source_revision"], str) or not metadata["source_revision"].strip():
        raise ValueError("source_revision must be a nonempty string")
    names = metadata["joint_names"]
    cameras = metadata["camera_names"]
    if not isinstance(names, list) or len(names) not in (26, 56) or any(not isinstance(item, str) or not item for item in names):
        raise ValueError("joint_names must contain the canonical 26 (h2) or 56 (h3) joints")
    if len(set(names)) != len(names):
        raise ValueError("joint_names must be unique")
    if not isinstance(cameras, list) or not cameras or any(not isinstance(item, str) or not item for item in cameras):
        raise ValueError("camera_names must be a nonempty list of strings")
    if metadata["action_mode"] != "joint_position":
        raise ValueError("only joint_position checkpoints are supported")
    if metadata["joint_unit"] != "rad":
        raise ValueError("joint_unit must be rad")
    frequency = metadata["control_frequency_hz"]
    if isinstance(frequency, bool) or not isinstance(frequency, (int, float)) or not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("control_frequency_hz must be finite and positive")
    horizon = metadata["action_horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("action_horizon must be a positive integer")
    if not isinstance(metadata["precision"], str) or not metadata["precision"].strip():
        raise ValueError("precision must be a nonempty string")
    normalization = metadata["normalization"]
    if not isinstance(normalization, dict) or not isinstance(normalization.get("kind"), str) or not normalization["kind"].strip():
        raise ValueError("normalization must contain a kind")
    if not isinstance(normalization.get("sha256"), str) or len(normalization["sha256"]) != 64:
        raise ValueError("normalization.sha256 must be a SHA-256 hex digest")
    try:
        int(normalization["sha256"], 16)
    except ValueError as exc:
        raise ValueError("normalization.sha256 must be hexadecimal") from exc


def _safe_relative_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"checkpoint file must be relative: {name!r}")
    path = (root / name).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"checkpoint file escapes root: {name!r}")
    return path


def build_manifest(root: Path, metadata: dict[str, Any], *, files: list[str]) -> dict[str, Any]:
    root = Path(root).resolve()
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata must be a mapping")
    _validate_metadata(metadata)
    if not isinstance(files, list) or not files or len(set(files)) != len(files):
        raise ValueError("files must be a nonempty list of unique relative paths")
    hashes: dict[str, str] = {}
    for name in files:
        path = _safe_relative_file(root, name)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"checkpoint file does not exist as a regular file: {name}")
        hashes[name] = _sha256(path)
    return {"schema_version": 1, **metadata, "files": hashes}


def validate_manifest(root: Path, manifest_name: str = "labimus_manifest.json") -> dict[str, Any]:
    import json

    root = Path(root).resolve()
    path = root / manifest_name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing checkpoint manifest: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid checkpoint manifest JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") not in (1, 2):
        raise ValueError("unsupported checkpoint manifest schema")
    _validate_metadata(manifest)
    if manifest["schema_version"] == 2:
        contract = manifest.get("robot_control_contract")
        if not isinstance(contract, dict) or contract.get("canonical_joint_names") != manifest["joint_names"]:
            raise ValueError("schema 2 robot_control_contract joints must match joint_names")
        if contract.get("action_dim") != len(manifest["joint_names"]) or contract.get("action_dim") not in (26, 56):
            raise ValueError("schema 2 action_dim must be 26 or 56 and match joint_names")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("checkpoint manifest files must be a nonempty mapping")
    for name, expected in files.items():
        file_path = _safe_relative_file(root, name)
        if file_path.is_symlink() or not file_path.is_file():
            raise ValueError(f"checkpoint file missing: {name}")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"invalid SHA-256 for checkpoint file: {name}")
        try:
            int(expected, 16)
        except ValueError as exc:
            raise ValueError(f"invalid SHA-256 for checkpoint file: {name}") from exc
        if _sha256(file_path) != expected:
            raise ValueError(f"checkpoint file hash mismatch: {name}")
    return manifest
