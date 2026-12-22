from pathlib import Path
from benchmark.core.paths import resolve_asset_path
def repo_root(): return Path(__file__).resolve().parents[2]
def benchmark_root(): return Path(__file__).resolve().parents[1]
def arena_root(): return Path(__import__("os").environ.get("ISAACLAB_ARENA_ROOT",repo_root()))
def resolve_benchmark_path(path):
 p=Path(path)
 if p.parts[:2]==("benchmark","assets") or p.parts[:1]==("assets",): return resolve_asset_path(p)
 if p.parts and p.parts[0]=="benchmark": p=Path(*p.parts[1:])
 return p.resolve() if p.is_absolute() else (benchmark_root()/p).resolve()
def resolve_repo_path(path):
 p=Path(path); return p.resolve() if p.is_absolute() else (repo_root()/p).resolve()
def resolve_arena_path(path):
 p=Path(path); return p.resolve() if p.is_absolute() else (arena_root()/p).resolve()
