from pathlib import Path
from benchmark.core.paths import resolve_labimus_paths, resolve_asset_path

def test_roots_are_configurable(tmp_path):
    env={"LABIMUS_ASSETS_ROOT":str(tmp_path/"a"),"LABIMUS_DATA_ROOT":str(tmp_path/"d"),"LABIMUS_CKPT_ROOT":str(tmp_path/"c")}
    got=resolve_labimus_paths(repo_root=tmp_path/"repo",environ=env)
    assert got.assets==tmp_path.joinpath("a").resolve()
    assert got.data==tmp_path.joinpath("d").resolve()
    assert got.checkpoints==tmp_path.joinpath("c").resolve()

def test_asset_path_uses_configured_root(tmp_path,monkeypatch):
    monkeypatch.setenv("LABIMUS_ASSETS_ROOT",str(tmp_path/"assets"))
    assert resolve_asset_path("benchmark/assets/usds/example.usd")== (tmp_path/"assets/usds/example.usd").resolve()
