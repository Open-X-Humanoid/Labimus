"""Prepare a LingBot LeRobot snapshot, robot mapping, and train-only statistics."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.dataset as arrow
import yaml


def action_windows(action, episode, horizon=50):
    windows = []
    for eid in np.unique(episode):
        x = action[episode == eid]
        indices = np.minimum(np.arange(len(x))[:, None] + np.arange(horizon), len(x)-1)
        windows.append(x[indices])
    return np.concatenate(windows)

def statistics(x):
    x = x.reshape(-1, x.shape[-1]).astype(np.float64)
    out = {k: f(x, axis=0).tolist() for k, f in
           [('mean', np.mean), ('std', np.std), ('min', np.min), ('max', np.max)]}
    out.update({k: np.quantile(x, q, axis=0).tolist() for k, q in
                [('q01', .01), ('q99', .99), ('q02', .02), ('q98', .98)]})
    return out

def prepare(source, output, template):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Output must be outside the source dataset")
    info = json.loads((source / "meta/info.json").read_text())
    dim, = info["features"]["observation.state"]["shape"]
    if dim not in (26, 56) or info["features"]["action"]["shape"] != [dim]:
        raise ValueError("Expected matching H2 (26) or H3 (56) state and action")
    arm, half = 7, dim // 2
    groups = {"arm.position": [(0, arm), (half, half + arm)],
              "hand.position": [(arm, half), (half + arm, dim)]}
    table = arrow.dataset(source / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "observation.state", "action"])
    rows = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    state = np.asarray(rows["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(rows["action"].to_pylist(), dtype=np.float32)
    episodes = rows["episode_index"].to_numpy()
    if (state.shape != (info["total_frames"], dim) or action.shape != state.shape
            or not np.isfinite(state).all() or not np.isfinite(action).all()
            or len(np.unique(episodes)) != info["total_episodes"]):
        raise ValueError("LeRobot metadata disagrees with the numeric samples")
    config = yaml.safe_load(template.read_text())
    horizon = int(config["train"].get("chunk_size", 50))
    if horizon < 1:
        raise ValueError("chunk_size must be positive")
    windows = action_windows(action, episodes, horizon)
    output.mkdir(parents=True)
    target = output / "train"
    shutil.copytree(source, target)
    stats_path = output / "norm_stats.json"
    robot = {}
    norms = {}
    for category, field, values in (("states", "observation.state", state), ("actions", "action", windows)):
        robot[category] = []
        for name, bounds in groups.items():
            columns = np.concatenate([np.arange(lo, hi) for lo, hi in bounds])
            key = f"{field}.{name}"
            norms[key] = statistics(values[..., columns])
            mapping = {"origin_keys": [{field: {"start": lo, "end": hi}} for lo, hi in bounds]}
            if category == "actions":
                mapping["subtract_state"] = False
            robot[category].append({key: mapping})
    stats_path.write_text(json.dumps({"norm_stats": norms}, allow_nan=False, indent=2) + "\n")
    robot["images"] = [{"observation.images.camera_top": {"origin_keys": "observation.images.head"}}]
    robot["norm_stats"] = str(stats_path)
    robot_dir = output / "robot_configs"
    robot_dir.mkdir()
    robot_name = "tianyi2_h2" if dim == 26 else "tianyi2_h3"
    (robot_dir / f"{robot_name}.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
    config["data"].update(data_name=robot_name, train_path=str(target),
                          robot_config_root=str(robot_dir), norm_stats_file=str(stats_path))
    if dim == 56:
        config["train"].update(action_dim=85, max_action_dim=85, max_state_dim=85)
    (output / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"LingBot input: {info['total_episodes']} episodes, {len(rows)} samples, {dim} joints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="LeRobot train split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True, help="Native LingBot YAML for the robot and model")
    args = parser.parse_args()
    prepare(args.source, args.output, args.template)


if __name__ == "__main__":
    main()
