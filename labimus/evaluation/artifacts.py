"""Model-independent checks for fresh and complete Arena evaluation artifacts."""
from __future__ import annotations

import csv
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


def output_paths(command):
    result = Path(command[command.index("--results_out") + 1])
    # Match eval_tianyi2 exactly, including a filename ending with a dot.
    episodes = Path(os.path.splitext(str(result))[0] + "_episodes.jsonl")
    csv_path = (Path(command[command.index("--csv_out") + 1])
                if "--csv_out" in command else episodes.with_suffix(".csv"))
    return result, episodes, csv_path


def checkpoint_identity(checkpoint):
    """Return content identities for a local model checkpoint's config and weights."""
    root = Path(checkpoint).expanduser().resolve()
    config = root / "config.json"
    model = root / "model.safetensors"
    if not config.is_file() or not model.is_file():
        raise FileNotFoundError(f"Checkpoint identity requires config.json and model.safetensors: {root}")

    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    return {"config_sha256": sha256(config), "model_sha256": sha256(model)}


def _reserved_paths(command):
    result, episodes, csv_path = output_paths(command)
    paths = [result, episodes, csv_path, result.with_name(result.name + ".launch.json")]
    if "--videos_out" in command:
        paths.append(Path(command[command.index("--videos_out") + 1]))
    return paths


def validate_outputs(command):
    """Never accept stale results or let one artifact overwrite another."""
    paths = _reserved_paths(command)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Result/JSONL/CSV/launch/video paths must be distinct")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing existing evaluation output: {path}")


@contextmanager
def reserve_outputs(command):
    """Hold per-artifact locks until the child exits and verification finishes.

    Lock files stay in the user's temporary lock directory to avoid inode races
    and creating output directories before preflight. Pass the yielded descriptors
    to the backend so it retains the locks if its launcher dies first.
    """
    validate_outputs(command)
    lock_dir = Path(tempfile.gettempdir()) / f"labimus-eval-locks-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    if lock_dir.is_symlink():
        raise ValueError(f"Evaluation lock directory must not be a symlink: {lock_dir}")
    with ExitStack() as stack:
        descriptors = []
        for path in sorted(p.resolve() for p in _reserved_paths(command)):
            lock_path = lock_dir / (hashlib.sha256(os.fsencode(path)).hexdigest() + ".lock")
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stream = stack.enter_context(os.fdopen(fd, "r+"))
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise FileExistsError(f"Evaluation output is in use: {path}") from exc
            descriptors.append(stream.fileno())
        # Another launcher may have completed between preflight and lock acquisition.
        validate_outputs(command)
        yield tuple(descriptors)


def validate_episode_outputs(command, num_episodes, *, evaluation_mode):
    """Exit zero is insufficient: require matching JSON, JSONL and CSV rows."""
    result_path, episodes_path, csv_path = output_paths(command)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        csv_rows = list(reader)
        columns = reader.fieldnames
    if (not isinstance(result, dict) or result.get("evaluation_mode") != evaluation_mode
            or result.get("episodes") != rows
            or len(rows) != num_episodes or len(csv_rows) != num_episodes):
        raise ValueError(f"{evaluation_mode} result/JSONL/CSV do not contain all requested episodes")
    if (any(not isinstance(row, dict) or type(row.get("episode")) is not int for row in rows)
            or [row["episode"] for row in rows] != list(range(num_episodes))
            or [row.get("episode") for row in csv_rows] != [str(i) for i in range(num_episodes)]):
        raise ValueError(f"{evaluation_mode} episode indexes are missing or duplicated")
    if '--base_mode' in command:
        from benchmark.evaluation.base_mode import validate_base_mode
        requested = validate_base_mode(command[command.index('--base_mode') + 1])
        if result.get('base_mode') != requested or any(row.get('base_mode') != requested for row in rows):
            raise ValueError(f'{evaluation_mode} base_mode differs from the requested physics protocol')
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if columns is None or len(columns) != len(keys) or set(columns) != set(keys):
        raise ValueError(f"{evaluation_mode} CSV columns differ from JSONL")
    for row, csv_row in zip(rows, csv_rows):
        expected = {key: (json.dumps(row.get(key), ensure_ascii=False)
                         if isinstance(row.get(key), (dict, list, tuple))
                         else "" if row.get(key) is None else str(row[key])) for key in keys}
        if csv_row != expected:
            raise ValueError(f"{evaluation_mode} CSV values differ from JSONL")
    return result
