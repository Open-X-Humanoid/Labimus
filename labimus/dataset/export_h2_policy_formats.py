"""Export H2/H3 LeRobot v3.0 splits to pi0.5 and GR00T N1.7 layouts.

The source is read only. Joint values stay the published next-state proxy.
Images stay 1280x720; each trainer resizes later. Normalization for pi0.5 is
computed from the train split only.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from PIL import Image

from benchmark.configs.tianyi2_hands import hand_for_action_dim, hand_spec
from labimus.dataset.converter_lerobot import build_order1_action

IMAGE_KEY = "observation.images.head"
SPLITS = ("train", "val")


def _json(value):
    return json.dumps(value, indent=2) + "\n"


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _fixed(values, width):
    array = np.asarray(values, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(array.reshape(-1), type=pa.float32()), width)


def _numeric_stats(array):
    array = np.asarray(array, dtype=np.float64)
    return {
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
        "mean": array.mean(axis=0).tolist(),
        "std": array.std(axis=0).tolist(),
        "count": [int(len(array))],
    }


class ImageStats:
    def __init__(self):
        self.frames = 0
        self.pixels = 0
        self.sum = np.zeros(3, dtype=np.float64)
        self.sumsq = np.zeros(3, dtype=np.float64)
        self.min = np.full(3, 255.0, dtype=np.float64)
        self.max = np.zeros(3, dtype=np.float64)

    def update(self, rgb):
        flat = rgb.reshape(-1, 3).astype(np.float64, copy=False)
        self.sum += flat.sum(axis=0)
        self.sumsq += np.square(flat).sum(axis=0)
        self.min = np.minimum(self.min, flat.min(axis=0))
        self.max = np.maximum(self.max, flat.max(axis=0))
        self.pixels += int(flat.shape[0])
        self.frames += 1

    def as_lerobot(self):
        mean = self.sum / self.pixels
        var = self.sumsq / self.pixels - np.square(mean)
        std = np.sqrt(np.maximum(var, 0))
        def nest(values):
            return [[[float(v / 255.0)]] for v in values]
        return {"min": nest(self.min), "max": nest(self.max), "mean": nest(mean),
                "std": nest(std), "count": [self.frames]}


def _episode_rows(source, episode_id):
    dataset = ds.dataset(source / "data", format="parquet")
    table = dataset.to_table(filter=ds.field("episode_index") == episode_id).sort_by("frame_index")
    if table.num_rows < 1:
        raise ValueError(f"Episode {episode_id} has no frames")
    return table


def _decode(item):
    if not item["bytes"]:
        raise ValueError("Embedded image bytes are required")
    with Image.open(__import__("io").BytesIO(item["bytes"])) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.dtype != np.uint8 or rgb.shape != (720, 1280, 3):
        raise ValueError(f"Expected 1280x720 RGB, got {rgb.shape} {rgb.dtype}")
    return rgb


def _open_video(path):
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264rgb", rate=30)
    stream.width = 1280
    stream.height = 720
    stream.pix_fmt = "rgb24"
    stream.options = {"crf": "0", "preset": "ultrafast"}
    return container, stream


def _parquet(path, state, action, episode_index, offset, task_index, annotation):
    count = len(state)
    columns = {
        "observation.state": _fixed(state, state.shape[1]),
        "action": _fixed(action, action.shape[1]),
        "timestamp": pa.array(np.arange(count) / 30, type=pa.float32()),
        "frame_index": pa.array(np.arange(count), type=pa.int64()),
        "episode_index": pa.array(np.full(count, episode_index), type=pa.int64()),
        "index": pa.array(np.arange(offset, offset + count), type=pa.int64()),
        "task_index": pa.array(np.full(count, task_index), type=pa.int64()),
    }
    if annotation:
        columns["annotation.human.action.task_description"] = columns["task_index"]
    pq.write_table(pa.table(columns), path)


def _info(total_episodes, total_frames, total_tasks, annotation, joints):
    features = {
        IMAGE_KEY: {"dtype": "video", "shape": [720, 1280, 3], "names": ["height", "width", "channels"],
                    "info": {"video.height": 720, "video.width": 1280, "video.channels": 3, "video.fps": 30,
                             "video.codec": "h264", "video.pix_fmt": "gbrp", "video.is_depth_map": False,
                             "has_audio": False}},
        "observation.state": {"dtype": "float32", "shape": [len(joints)], "names": joints},
        "action": {"dtype": "float32", "shape": [len(joints)], "names": joints},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    if annotation:
        features["annotation.human.action.task_description"] = {"dtype": "int64", "shape": [1], "names": None}
    return {"codebase_version": "v2.1", "robot_type": None, "total_episodes": total_episodes,
            "total_frames": total_frames, "total_tasks": total_tasks, "total_videos": total_episodes,
            "total_chunks": 1, "chunks_size": 1000, "fps": 30, "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features}


def _modality(spec):
    groups = {}
    start = 0
    for name, width in spec["group_sizes"].items():
        groups[name] = {"start": start, "end": start + width}
        start += width
    return {"state": groups, "action": groups, "video": {"head": {"original_key": IMAGE_KEY}},
            "annotation": {"human.action.task_description": {}}}


def _norm_stats(state, action):
    def pack(array):
        array = np.asarray(array, dtype=np.float64)
        return {"mean": array.mean(axis=0).tolist(), "std": array.std(axis=0).tolist(),
                "q01": np.quantile(array, 0.01, axis=0).tolist(),
                "q99": np.quantile(array, 0.99, axis=0).tolist()}
    return {"norm_stats": {"state": pack(state), "actions": pack(action)}}


def _complete(path, episodes):
    marker = path / "provenance.json"
    if not marker.is_file():
        return False
    saved = json.loads(marker.read_text())
    return saved.get("total_episodes") == episodes and saved.get("complete") is True


def export_split(dataset_root, name, split):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Dataset name must be one directory component")
    source = dataset_root / name / "lerobot" / split
    info = json.loads((source / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0" or info.get("fps") != 30:
        raise ValueError(f"{name}/{split} is not a 30 Hz LeRobot v3.0 dataset")
    dim, = info["features"]["observation.state"]["shape"]
    hand = hand_for_action_dim(dim)
    spec = hand_spec(hand)
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature["shape"] != [dim] or (hand == "h3" and feature["names"] != spec["joint_names"]):
            raise ValueError(f"{name}/{split}: noncanonical {key} joint layout")
    canonical = _read_jsonl(source / "canonical_metadata.jsonl")
    if [row["episode_id"] for row in canonical] != list(range(len(canonical))):
        raise ValueError("Canonical episode ids are not 0..N-1 in order")
    if len(canonical) != info["total_episodes"]:
        raise ValueError("Canonical metadata count differs from info.json")
    tasks = pq.read_table(source / "meta/tasks.parquet").to_pylist()
    task_map = {int(row["task_index"]): row["__index_level_0__"] for row in tasks}
    if not task_map or any(not str(text).strip() for text in task_map.values()):
        raise ValueError("Missing task language")
    openpi = dataset_root / name / "openpi" / f"{name}_{split}"
    gr00t = dataset_root / name / "gr00t" / f"{name}_{split}"
    assets = dataset_root / name / "openpi" / "assets" / f"{name}_{split}"
    targets = (openpi, gr00t)
    if all(_complete(path, len(canonical)) for path in targets) and (split != "train" or (assets / "norm_stats.json").is_file()):
        print(f"skip complete {name}/{split}", flush=True)
        return
    if any(path.exists() for path in targets) or assets.exists():
        raise FileExistsError(f"Refusing partial export for {name}/{split}")
    staging = {key: Path(f"{path}.staging") for key, path in (("openpi", openpi), ("gr00t", gr00t))}
    for path in staging.values():
        if path.exists():
            shutil.rmtree(path)
        (path / "data/chunk-000").mkdir(parents=True)
        (path / f"videos/chunk-000/{IMAGE_KEY}").mkdir(parents=True)
        (path / "meta").mkdir()
    episodes, checks = [], []
    image_stats, episode_image_stats = ImageStats(), []
    states, actions = [], []
    offset = 0
    try:
        for row in canonical:
            episode_id = row["episode_id"]
            table = _episode_rows(source, episode_id)
            count = table.num_rows
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if state.shape != (count, dim) or action.shape != state.shape:
                raise ValueError(f"Bad joint shape in {name}/{split} episode {episode_id}")
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Nonfinite joints in episode {episode_id}")
            frame_index = table["frame_index"].to_numpy()
            if not np.array_equal(frame_index, np.arange(count)):
                raise ValueError(f"Frame index is not 0..T-1 in episode {episode_id}")
            with h5py.File(row["source_file"], "r") as handle:
                joints = build_order1_action(handle["puppet"], hand=hand)
            if joints.shape[1] != dim or not np.array_equal(state, joints[:-1]) or not np.array_equal(action, joints[1:]):
                raise ValueError(f"LeRobot joints differ from source HDF5 in episode {episode_id}")
            task_ids = table["task_index"].to_numpy()
            if len(set(task_ids.tolist())) != 1:
                raise ValueError(f"Episode {episode_id} mixes tasks")
            task_index = int(task_ids[0])
            instruction = task_map[task_index]
            video_name = f"episode_{episode_id:06d}.mp4"
            container, stream = _open_video(staging["openpi"] / f"videos/chunk-000/{IMAGE_KEY}" / video_name)
            decoded, one_stats = [], ImageStats()
            try:
                for item in table[IMAGE_KEY].to_pylist():
                    rgb = _decode(item)
                    decoded.append(rgb)
                    one_stats.update(rgb)
                    image_stats.update(rgb)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            finally:
                container.close()
            if len(decoded) != count:
                raise ValueError(f"Decoded frame count mismatch in episode {episode_id}")
            video_src = staging["openpi"] / f"videos/chunk-000/{IMAGE_KEY}" / video_name
            video_dst = staging["gr00t"] / f"videos/chunk-000/{IMAGE_KEY}" / video_name
            video_dst.hardlink_to(video_src)
            _parquet(staging["openpi"] / f"data/chunk-000/episode_{episode_id:06d}.parquet",
                     state, action, episode_id, offset, task_index, annotation=False)
            _parquet(staging["gr00t"] / f"data/chunk-000/episode_{episode_id:06d}.parquet",
                     state, action, episode_id, offset, task_index, annotation=True)
            episodes.append({"episode_index": episode_id, "tasks": [instruction], "length": count})
            episode_image_stats.append(one_stats.as_lerobot())
            states.append(state)
            actions.append(action)
            checks.append({"episode_index": episode_id, "frames": count, "source_file": row["source_file"],
                           "source_sha256": row.get("source_sha256"), "hdf5_numeric_exact": True})
            offset += count
            print(f"{name}/{split} episode {episode_id}: {count} frames", flush=True)
        if offset != info["total_frames"]:
            raise ValueError(f"Frame total {offset} != info.json {info['total_frames']}")
        all_state, all_action = np.concatenate(states), np.concatenate(actions)
        task_rows = [{"task_index": key, "task": task_map[key]} for key in sorted(task_map)]
        for key, annotation in (("openpi", False), ("gr00t", True)):
            meta = staging[key] / "meta"
            (meta / "info.json").write_text(_json(_info(len(episodes), offset, len(task_rows), annotation, spec['joint_names'])))
            (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes))
            (meta / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in task_rows))
            stats = {"observation.state": _numeric_stats(all_state), "action": _numeric_stats(all_action),
                     IMAGE_KEY: image_stats.as_lerobot()}
            (meta / "stats.json").write_text(_json(stats))
            per_episode = []
            for episode, image in zip(checks, episode_image_stats):
                per_episode.append({"episode_index": episode["episode_index"], "stats": {
                    "observation.state": _numeric_stats(states[episode["episode_index"]]),
                    "action": _numeric_stats(actions[episode["episode_index"]]),
                    IMAGE_KEY: image}})
            (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in per_episode))
        (staging["gr00t"] / "meta/modality.json").write_text(_json(_modality(spec)))
        provenance = {"complete": True, "source": str(source), "total_episodes": len(episodes), "total_frames": offset,
                      "action_semantics": "absolute next-state proxy in radians", "image_shape": [720, 1280, 3],
                      "norm_stats_split": "train" if split == "train" else None, "episodes": checks}
        for path in staging.values():
            (path / "provenance.json").write_text(_json(provenance))
        if split == "train":
            assets.parent.mkdir(parents=True, exist_ok=True)
            if assets.exists():
                raise FileExistsError(assets)
            assets.mkdir()
            (assets / "norm_stats.json").write_text(_json(_norm_stats(all_state, all_action)))
        for key, final in (("openpi", openpi), ("gr00t", gr00t)):
            staging[key].rename(final)
            staging[key] = final
        print(f"published {name}/{split}: {len(episodes)} episodes, {offset} frames", flush=True)
    finally:
        for path in staging.values():
            if path.name.endswith(".staging") and path.exists():
                shutil.rmtree(path)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    names = (args.name,)
    splits = (args.split,) if args.split else SPLITS
    for name in names:
        for split in splits:
            if (args.root / name / "lerobot" / split / "meta/info.json").is_file():
                export_split(args.root, name, split)
            elif args.split or split == "train":
                parser.error(f"Missing LeRobot {name}/{split}")


if __name__ == "__main__":
    main()
