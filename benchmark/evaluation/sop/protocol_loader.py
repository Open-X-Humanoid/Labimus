# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Load SOP protocol specs from their DSL files.

The benchmark side reaches these through ``config_loader.load_protocol(name)``;
this is the Arena equivalent. Without it the DSL documents are inert and specs
have to be hand-built in Python, which defeats the point of the protocol being
data rather than code.

Specs live in ``benchmark/configs/protocol/cfg_<name>.toml``.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from benchmark.evaluation.sop.protocol_parser import ProtocolParser, ProtocolSpec

PROTOCOL_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "protocol"


def protocol_path(name: str) -> Path:
    """Path of the DSL file backing protocol ``name``."""
    return PROTOCOL_CONFIG_DIR / f"cfg_{name}.toml"


def available_protocols() -> list[str]:
    """Names of every protocol DSL file present."""
    if not PROTOCOL_CONFIG_DIR.is_dir():
        return []
    return sorted(p.stem[len("cfg_"):] for p in PROTOCOL_CONFIG_DIR.glob("cfg_*.toml"))


def load_protocol_spec(name: str, validate: bool = True) -> ProtocolSpec:
    """Parse protocol ``name`` from its DSL file.

    Args:
        name: protocol name, i.e. the ``cfg_<name>.toml`` stem.
        validate: run the DSL validator and raise on any error. The checks the
            paper credits the validator with -- weights summing to one, ordering
            referring to declared steps -- only bind if this stays on.

    Raises:
        FileNotFoundError: no such protocol file.
        ValueError: the spec is invalid (only when ``validate``).
    """
    path = protocol_path(name)
    if not path.is_file():
        known = ", ".join(available_protocols()) or "(none)"
        raise FileNotFoundError(f"No protocol spec {name!r} at {path}. Available: {known}")

    with open(path, "rb") as f:
        config: dict[str, Any] = tomllib.load(f)

    spec = ProtocolParser.parse(config)
    if validate:
        errors = ProtocolParser.validate(spec)
        if errors:
            raise ValueError(f"Protocol spec {name!r} is invalid: {errors}")
    return spec
