"""Exercise the real launcher with short child processes instead of Isaac Sim."""
import csv
import json
from pathlib import Path
import sys
import subprocess
import time

import pytest

from benchmark.scripts import eval_atomic as launcher
from labimus.evaluation.results import EvaluationResultWriter


def prepare_launch(tmp_path, monkeypatch, *, policy="dp", child="pass", csv_out=None):
    task = tmp_path / "task.json"
    task.write_text("{}")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    result = tmp_path / "results.json"
    argv = ["eval_atomic.py", "--policy", policy, "--task", str(task),
            "--checkpoint", str(checkpoint), "--scene_id", "b101000",
            "--atomic_step", "open_balance_door", "--results_out", str(result),
            "--num_episodes", "2", "--seed", "19", "--language_instruction", "Open the balance door."]
    if policy == "fastwam":
        argv += ["--fastwam_task_id", "101a"]
    if csv_out is not None:
        argv += ["--csv_out", str(csv_out)]
    native_builder = launcher.build_command

    def child_command(args):
        # Keep every real CLI mapping; replace only the expensive simulator entry.
        return [sys.executable, "-c", child, *native_builder(args)[2:]]

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(launcher, "build_command", child_command)
    return result


def write_artifacts(folder, corruption=None):
    """Two completed but unsuccessful episodes are a valid evaluation run."""
    folder.mkdir()
    rows = [dict(episode=i, evaluation_mode="atomic", atomic_step="open_balance_door",
                 policy="dp_labimus", seed=19, scene_id="b101000", success=False, base_mode="floating",
                 prediction_horizon=16, action_chunk_shape=[8, 26]) for i in range(2)]
    if corruption == "count":
        rows.pop()
    elif corruption == "indexes":
        rows[1]["episode"] = 0
    elif corruption in ("atomic_step", "policy", "scene_id", "evaluation_mode"):
        rows[0][corruption] = "wrong"
    elif corruption == "seed":
        rows[0]["seed"] = 7
    result = dict(evaluation_mode="atomic", num_episodes=2, episodes=rows, workflow_lifecycle=None, base_mode="floating")
    if corruption == "mode":
        result["evaluation_mode"] = "workflow"
    (folder / "results.json").write_text(json.dumps(result))
    writer = EvaluationResultWriter(folder / "results_episodes.jsonl")
    for row in rows:
        writer.write_episode(row)
    writer.finalize()
    if corruption in ("csv_value", "csv_column"):
        path = folder / "results_episodes.csv"
        with path.open(newline="") as stream:
            table = list(csv.DictReader(stream))
        if corruption == "csv_value":
            table[0]["action_chunk_shape"] = "[16, 26]"
        else:
            for row in table:
                row.pop("prediction_horizon")
        with path.open("w", newline="") as stream:
            writer_csv = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer_csv.writeheader()
            writer_csv.writerows(table)
    elif corruption in ("results.json", "results_episodes.jsonl", "results_episodes.csv"):
        (folder / corruption).unlink()
    elif corruption == "malformed":
        (folder / "results.json").write_text("{")


def copying_child(source, dest):
    return ("import pathlib,shutil; "
            f"src=pathlib.Path({str(source)!r}); dst=pathlib.Path({str(dest)!r}); "
            "[shutil.copy2(p,dst/p.name) for p in src.iterdir()]")


@pytest.mark.parametrize("policy", ["act", "dp", "pi05", "gr00t", "lingbot", "fastwam"])
def test_zero_exit_without_results_is_not_success(tmp_path, monkeypatch, policy):
    result = prepare_launch(tmp_path, monkeypatch, policy=policy)
    assert launcher.main() == 1
    record = json.loads(result.with_name(result.name + ".launch.json").read_text())
    assert record["status"] == "output_verification_failed"
    assert record["backend_exit_code"] == 0 and record["exit_code"] == 1


def test_complete_unsuccessful_atomic_episodes_are_accepted(tmp_path, monkeypatch):
    source = tmp_path / "fixture"
    write_artifacts(source)
    result = prepare_launch(tmp_path, monkeypatch, child=copying_child(source, tmp_path))
    assert launcher.main() == 0
    record = json.loads(result.with_name(result.name + ".launch.json").read_text())
    assert record["output_verification"] == "passed" and record["status"] == "finished"


@pytest.mark.parametrize("corruption", ["results.json", "results_episodes.jsonl", "results_episodes.csv",
    "count", "indexes", "mode", "atomic_step", "policy", "seed", "scene_id", "evaluation_mode",
    "csv_value", "csv_column", "malformed"])
def test_incomplete_or_mismatched_atomic_outputs_fail(tmp_path, monkeypatch, corruption):
    source = tmp_path / "fixture"
    write_artifacts(source, corruption)
    result = prepare_launch(tmp_path, monkeypatch, child=copying_child(source, tmp_path))
    assert launcher.main() == 1
    record = json.loads(result.with_name(result.name + ".launch.json").read_text())
    assert record["backend_exit_code"] == 0 and record["output_verification"] == "failed"


def test_backend_failure_retains_original_exit_code(tmp_path, monkeypatch):
    result = prepare_launch(tmp_path, monkeypatch, child="raise SystemExit(7)")
    assert launcher.main() == 7
    record = json.loads(result.with_name(result.name + ".launch.json").read_text())
    assert record["backend_exit_code"] == 7 and record["exit_code"] == 7
    assert record["status"] == "failed"


@pytest.mark.parametrize("existing", ["results.json", "results_episodes.jsonl", "results_episodes.csv",
                                      "results.json.launch.json"])
def test_stale_artifact_is_preserved_and_prevents_launch(tmp_path, monkeypatch, existing):
    marker = tmp_path / "child_started"
    prepare_launch(tmp_path, monkeypatch, child=f"open({str(marker)!r},'w').close()")
    stale = tmp_path / existing
    stale.write_text("keep")
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 2 and not marker.exists()
    assert stale.read_text() == "keep"


@pytest.mark.parametrize("collision", ["results.json", "results_episodes.jsonl", "results.json.launch.json"])
def test_output_path_collision_prevents_launch(tmp_path, monkeypatch, collision):
    marker = tmp_path / "child_started"
    prepare_launch(tmp_path, monkeypatch, csv_out=tmp_path / collision,
                   child=f"open({str(marker)!r},'w').close()")
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 2 and not marker.exists()


def test_trailing_dot_result_name_protects_native_episode_path(tmp_path, monkeypatch):
    marker = tmp_path / "child_started"
    prepare_launch(tmp_path, monkeypatch, child=f"open({str(marker)!r},'w').close()")
    sys.argv[sys.argv.index("--results_out") + 1] = str(tmp_path / "results.")
    stale = tmp_path / "results_episodes.jsonl"
    stale.write_text("keep")
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 2 and not marker.exists()
    assert stale.read_text() == "keep"


@pytest.mark.parametrize("overlap", ["episode_stem", "custom_csv"])
@pytest.mark.parametrize("terminate_owner", [False, True])
def test_concurrent_launch_cannot_claim_another_runs_artifacts(tmp_path, monkeypatch, overlap, terminate_owner):
    ready = tmp_path / "first_started"
    second_started = tmp_path / "second_started"
    custom_csv = tmp_path / "shared.csv" if overlap == "custom_csv" else None
    prepare_launch(tmp_path, monkeypatch, csv_out=custom_csv,
                   child=f"open({str(second_started)!r},'w').close()")
    first_child = f"import sys; open({str(ready)!r},'w').close(); sys.stdin.read()"
    runner = ("import sys; from benchmark.scripts import eval_atomic as la; "
              "original=la.build_command; "
              f"la.build_command=lambda a:[sys.executable,'-c',{first_child!r},*original(a)[2:]]; "
              "sys.exit(la.main())")
    process = subprocess.Popen([sys.executable, "-c", runner, *sys.argv[1:]],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "First launcher never reached the controlled child"
        if terminate_owner:
            # The simulator child remains alive with its stdin pipe still open.
            process.terminate()
            process.wait(timeout=10)
        name = "results.txt" if overlap == "episode_stem" else "other.json"
        sys.argv[sys.argv.index("--results_out") + 1] = str(tmp_path / name)
        with pytest.raises(SystemExit) as exc:
            launcher.main()
        assert exc.value.code == 2 and not second_started.exists()
    finally:
        process.communicate(input="", timeout=10)


def test_video_directory_can_contain_fresh_result_files(tmp_path, monkeypatch):
    source = tmp_path / "fixture"
    write_artifacts(source)
    folder = tmp_path / "fresh_run"
    prepare_launch(tmp_path, monkeypatch, child=copying_child(source, folder))
    sys.argv[sys.argv.index("--results_out") + 1] = str(folder / "results.json")
    sys.argv += ["--videos_out", str(folder)]
    assert launcher.main() == 0
    record = json.loads((folder / "results.json.launch.json").read_text())
    assert record["output_verification"] == "passed"


def test_launch_record_is_not_counted_as_a_benchmark_result(tmp_path):
    from benchmark.evaluation.aggregate import _load_results, aggregate
    result = dict(task="101", policy="dp_labimus", seed=19, num_episodes=2, metrics={"success_rate": 0.0})
    (tmp_path / "results.json").write_text(json.dumps(result))
    (tmp_path / "results.json.launch.json").write_text(json.dumps(dict(mode="atomic", status="finished")))
    summary = aggregate(_load_results(str(tmp_path)))
    assert len(summary["groups"]) == 1
    assert summary["groups"][0]["num_runs"] == 1
