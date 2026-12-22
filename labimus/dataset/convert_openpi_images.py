"""Write OpenPI image datasets for pi0.5 without touching the mp4 export.

Joint columns are copied from the existing OpenPI parquet. Image bytes are
copied from the source LeRobot v3 split. The published mp4 directories stay
in place because GR00T hardlinks those files.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from datasets import Dataset, Features, Image, Sequence, Value
from PIL import Image as PILImage

IMAGE_KEY = "observation.images.head"
TASKS = ("tianyi2_103_funnel", "tianyi2_107_funnel_a", "tianyi2_107_funnel_b")
NUMERIC = ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index")

def _json(value):
    return json.dumps(value, indent=2) + "\n"


def _features(dim):
    return Features({
        IMAGE_KEY: Image(),
        "observation.state": Sequence(Value("float32"), length=dim),
        "action": Sequence(Value("float32"), length=dim),
        "timestamp": Value("float32"),
        "frame_index": Value("int64"),
        "episode_index": Value("int64"),
        "index": Value("int64"),
        "task_index": Value("int64"),
    })


def _complete(path, episodes, frames):
    marker = path / "provenance.json"
    if not marker.is_file():
        return False
    saved = json.loads(marker.read_text())
    return (
        saved.get("complete") is True
        and saved.get("total_episodes") == episodes
        and saved.get("total_frames") == frames
        and saved.get("image_dtype") == "image"
    )


def _source_images(source):
    table = ds.dataset(source / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", IMAGE_KEY])
    episode_index = table["episode_index"].to_numpy()
    frame_index = table["frame_index"].to_numpy()
    images = table[IMAGE_KEY].to_pylist()
    grouped = {}
    for position in np.lexsort((frame_index, episode_index)):
        item = images[position]
        if not item or not item.get("bytes"):
            raise ValueError(f"Missing image bytes at row {position}")
        episode = int(episode_index[position])
        frames = grouped.setdefault(episode, [])
        if int(frame_index[position]) != len(frames):
            raise ValueError(f"Source frame index is not contiguous in episode {episode}")
        frames.append({"bytes": item["bytes"], "path": item.get("path") or f"frame-{len(frames):06d}.png"})
    return grouped


def _numeric(path):
    table = pq.read_table(path, columns=list(NUMERIC))
    values = {}
    for key in NUMERIC:
        column = table[key].to_pylist()
        if key in ("observation.state", "action"):
            values[key] = np.asarray(column, dtype=np.float32)
        elif key == "timestamp":
            values[key] = np.asarray(column, dtype=np.float32)
        else:
            values[key] = np.asarray(column, dtype=np.int64)
    return values


def _write_episode(path, numeric, images):
    count = len(images)
    payload = {
        IMAGE_KEY: images,
        "observation.state": numeric["observation.state"].tolist(),
        "action": numeric["action"].tolist(),
        "timestamp": numeric["timestamp"].tolist(),
        "frame_index": numeric["frame_index"].tolist(),
        "episode_index": numeric["episode_index"].tolist(),
        "index": numeric["index"].tolist(),
        "task_index": numeric["task_index"].tolist(),
    }
    if any(len(payload[key]) != count for key in payload):
        raise ValueError(f"Column length mismatch for {path}")
    Dataset.from_dict(payload, features=_features(numeric['action'].shape[1])).to_parquet(path)


def _read_back(path):
    table = pq.read_table(path)
    images = table[IMAGE_KEY].to_pylist()
    numeric = {}
    for key in NUMERIC:
        column = table[key].to_pylist()
        if key in ("observation.state", "action", "timestamp"):
            numeric[key] = np.asarray(column, dtype=np.float32)
        else:
            numeric[key] = np.asarray(column, dtype=np.int64)
    return numeric, images


def _check_episode(episode_id, numeric, images, written):
    back_numeric, back_images = _read_back(written)
    count = len(images)
    if len(back_images) != count:
        raise ValueError(f"Episode {episode_id} wrote {len(back_images)} images, expected {count}")
    for key in NUMERIC:
        if not np.array_equal(back_numeric[key], numeric[key]):
            raise ValueError(f"Episode {episode_id} changed {key}")
    if not np.array_equal(numeric["frame_index"], np.arange(count)):
        raise ValueError(f"Episode {episode_id} frame index is not 0..T-1")
    if not np.all(numeric["episode_index"] == episode_id):
        raise ValueError(f"Episode {episode_id} mixed episode ids")
    for frame_index, (source, saved) in enumerate(zip(images, back_images)):
        if saved["bytes"] != source["bytes"]:
            raise ValueError(f"Episode {episode_id} frame {frame_index} image bytes differ")
    mid = count // 2
    with PILImage.open(__import__("io").BytesIO(images[mid]["bytes"])) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.dtype != np.uint8 or rgb.shape != (720, 1280, 3):
        raise ValueError(f"Episode {episode_id} middle frame is {rgb.shape} {rgb.dtype}")


def _info(source_info):
    info = json.loads(json.dumps(source_info))
    info["features"][IMAGE_KEY] = {
        "dtype": "image",
        "shape": [3, 720, 1280],
        "names": ["channels", "height", "width"],
    }
    info["total_videos"] = 0
    info["video_path"] = None
    return info


def convert_split(root, task, split):
    source = root / task / "lerobot" / split
    if not task or Path(task).name != task or task in {".", ".."}:
        raise ValueError("Dataset name must be one directory component")
    source_info = json.loads((source / "meta/info.json").read_text())
    episodes, frames = source_info["total_episodes"], source_info["total_frames"]
    video = root / task / "openpi" / f"{task}_{split}"
    final = root / task / "openpi-image" / f"{task}_{split}"
    if _complete(final, episodes, frames):
        print(f"skip complete {task}/{split}", flush=True)
        return
    if final.exists():
        raise FileExistsError(f"Refusing partial image dataset {final}")
    staging = Path(f"{final}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    provenance = json.loads((video / "provenance.json").read_text())
    if provenance.get("total_episodes") != episodes or provenance.get("total_frames") != frames:
        raise ValueError(f"{task}/{split} provenance is {provenance.get('total_episodes')} episodes, {provenance.get('total_frames')} frames")
    info = json.loads((video / "meta/info.json").read_text())
    if info.get("total_episodes") != episodes or info.get("total_frames") != frames:
        raise ValueError(f"{task}/{split} info.json does not match the expected counts")
    print(f"read source images {task}/{split}", flush=True)
    grouped = _source_images(source)
    total = 0
    try:
        (staging / "data/chunk-000").mkdir(parents=True)
        (staging / "meta").mkdir()
        for episode_id in range(episodes):
            images = grouped.get(episode_id)
            parquet = video / f"data/chunk-000/episode_{episode_id:06d}.parquet"
            if images is None or not parquet.is_file():
                raise ValueError(f"Missing episode {episode_id} for {task}/{split}")
            numeric = _numeric(parquet)
            if len(images) != len(numeric["frame_index"]):
                raise ValueError(f"Episode {episode_id} has {len(images)} images and {len(numeric['frame_index'])} rows")
            written = staging / f"data/chunk-000/episode_{episode_id:06d}.parquet"
            _write_episode(written, numeric, images)
            _check_episode(episode_id, numeric, images, written)
            total += len(images)
            print(f"{task}/{split} episode {episode_id}: {len(images)} frames", flush=True)
        if total != frames or set(grouped) != set(range(episodes)):
            raise ValueError(f"{task}/{split} wrote {total} frames from episodes {sorted(grouped)}")
        for name in ("episodes.jsonl", "tasks.jsonl", "stats.json", "episodes_stats.jsonl"):
            shutil.copy2(video / "meta" / name, staging / "meta" / name)
        (staging / "meta/info.json").write_text(_json(_info(info)))
        saved = dict(provenance)
        saved["image_dtype"] = "image"
        saved["image_bytes"] = "copied from lerobot v3 embedded bytes"
        saved["video_dataset"] = str(video)
        (staging / "provenance.json").write_text(_json(saved))
        _open_with_lerobot(staging, f"{task}_{split}", frames)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, final)
        print(f"published {task}/{split}: {episodes} episodes, {frames} frames", flush=True)
    finally:
        if staging.exists() and staging.name.endswith(".staging"):
            shutil.rmtree(staging)


def _open_with_lerobot(root, repo_id, frames):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=root)
    if dataset.meta.features[IMAGE_KEY]["dtype"] != "image":
        raise ValueError(f"{repo_id} dtype is {dataset.meta.features[IMAGE_KEY]['dtype']}")
    if dataset.num_frames != frames or dataset.meta.video_keys:
        raise ValueError(f"{repo_id} opened as {dataset.num_frames} frames with videos {dataset.meta.video_keys}")
    for index in (0, frames // 2, frames - 1):
        item = dataset[index]
        image = item[IMAGE_KEY]
        if tuple(image.shape) != (3, 720, 1280):
            raise ValueError(f"{repo_id} sample {index} image shape is {tuple(image.shape)}")
    print(f"opened {repo_id} with LeRobot image loader", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    args = parser.parse_args()
    convert_split(args.root, args.name, args.split)


if __name__ == "__main__":
    main()
