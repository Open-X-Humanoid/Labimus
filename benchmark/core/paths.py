"""Portable roots for code, assets, datasets, and model checkpoints."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

@dataclass(frozen=True)
class LabimusPaths:
    repository: Path
    assets: Path
    data: Path
    checkpoints: Path
    runs: Path

def _resolved(value): return Path(value).expanduser().resolve()

def resolve_labimus_paths(*, repo_root=None, environ: Mapping[str, str] | None=None):
    env=os.environ if environ is None else environ
    repo=_resolved(repo_root or env.get("LABIMUS_REPO_ROOT") or Path(__file__).resolve().parents[2])
    return LabimusPaths(repo, _resolved(env.get("LABIMUS_ASSETS_ROOT",repo/"benchmark"/"assets")),
      _resolved(env.get("LABIMUS_DATA_ROOT",repo/"data")),
      _resolved(env.get("LABIMUS_CKPT_ROOT",repo/"checkpoints")),
      _resolved(env.get("LABIMUS_RUNS_ROOT",repo/"runs")))

def resolve_asset_path(path):
    value=Path(path).expanduser()
    if value.is_absolute(): return value.resolve()
    parts=value.parts
    if parts[:2]==("benchmark","assets"): parts=parts[2:]
    elif parts[:1]==("assets",): parts=parts[1:]
    return (resolve_labimus_paths().assets.joinpath(*parts)).resolve()

def subprocess_environment(repo_root, environ=None):
    source=os.environ if environ is None else environ
    env=dict(source); repo=_resolved(repo_root)
    entries=[str(repo)]+list(filter(None,env.get("PYTHONPATH","").split(os.pathsep)))
    env["PYTHONPATH"]=os.pathsep.join(dict.fromkeys(entries))
    return env
