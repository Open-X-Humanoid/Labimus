# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert aligned H2/H3 HDF5 episodes to a local image-based LeRobot dataset.

State order: left arm, left hand, right arm, right hand. Each arm has
7 joints; each hand has 6 (H2) or 21 (H3).
Actions are next-state proxies from measured feedback: action[t] = state[t+1].
They are not controller command targets; master and raw fields are unused.
Only camera_head JPEGs are read and decoded to RGB. The final raw frame is
omitted because it has no successor. Nothing is uploaded.
"""
from __future__ import annotations

import h5py
import numpy as np

from benchmark.configs.tianyi2_hands import hand_spec


def build_order1_action(puppet_group: h5py.Group, *, hand: str = "h2") -> np.ndarray:
    """Read the four aligned feedback fields in the canonical joint order."""
    hand_dof = hand_spec(hand)["hand_dof"]
    fields = (
        ("arm_left_position_align", 7),
        ("end_effector_left_position_align", hand_dof),
        ("arm_right_position_align", 7),
        ("end_effector_right_position_align", hand_dof),
    )
    arrays = []
    for field, width in fields:
        values = np.asarray(puppet_group[f"{field}/data"], dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != width:
            raise ValueError(f"{field}: expected shape (T, {width}), got {values.shape}")
        if arrays and len(values) != len(arrays[0]):
            raise ValueError(f"{field}: aligned frame counts disagree")
        if not np.isfinite(values).all():
            raise ValueError(f"{field}: non-finite feedback")
        arrays.append(values)
    if len(arrays[0]) < 2:
        raise ValueError("an episode needs at least two aligned frames")
    return np.concatenate(arrays, axis=1)


def extract_episode_frames(hdf5_path: str, *, hand: str = "h2") -> list[dict]:
    """One episode HDF5 file -> list of per-frame dicts, length T-1 (T = raw
    puppet_align frame count; the last raw frame is dropped since it has no
    successor to serve as its action). Each dict:
        state:  float32 order-1, puppet_align[t]
        action: float32 order-1, puppet_align[t+1] (next-state proxy)
        image:  (H, W, 3) uint8 RGB (converted from the source's BGR encoding)
        task:   str, the episode's language_instruction (repeated per frame)

    Raises RuntimeError (not silently blank) if any camera_head JPEG frame
    fails to decode; the caller (convert_directory_to_lerobot_dataset) skips
    the whole episode when this happens.
    """
    import cv2

    with h5py.File(hdf5_path, "r") as f:
        puppet = f["puppet"]
        order1 = build_order1_action(puppet, hand=hand)
        num_raw_frames = order1.shape[0]

        color_images = f["camera_observations/color_images/camera_head"]
        if len(color_images) != num_raw_frames:
            raise ValueError(
                f"{hdf5_path}: camera_head has {len(color_images)} frames, "
                f"puppet_align has {num_raw_frames}"
            )

        instruction_raw = f["metadata/language_instruction"][()]
        instruction = instruction_raw.decode("utf-8") if isinstance(instruction_raw, bytes) else str(instruction_raw)

        frames = []
        for t in range(num_raw_frames - 1):
            raw = color_images[t]
            jpeg_bytes = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
            try:
                img_bgr = cv2.imdecode(jpeg_bytes, cv2.IMREAD_COLOR)
            except cv2.error as exc:
                raise RuntimeError(
                    f"{hdf5_path}: failed to decode camera_head JPEG at frame {t}"
                ) from exc
            if img_bgr is None:
                raise RuntimeError(f"{hdf5_path}: failed to decode camera_head JPEG at frame {t}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            frames.append({
                "state": order1[t].astype(np.float32, copy=True),
                "action": order1[t + 1].astype(np.float32, copy=True),  # next-state proxy
                "image": img_rgb,
                "task": instruction,
            })

    return frames


def convert_directory_to_lerobot_dataset(
    source_dir: str, repo_id: str, root: str, fps: int = 30, num_demos: int | None = None, *, hand: str = "h2",
):
    """Convert sorted, nonrecursive *.hdf5 episodes; infer the image shape.

    Corrupt JPEG episodes are logged and skipped in full. Schema errors fail
    the run. The output root must be new; no existing dataset is overwritten.
    """
    import glob
    import json
    from pathlib import Path
    import os

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if type(fps) is not int or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if num_demos is not None and (type(num_demos) is not int or num_demos <= 0):
        raise ValueError("num_demos must be a positive integer")
    if Path(root).exists():
        raise FileExistsError(f"output root already exists: {root}")
    files = sorted(glob.glob(os.path.join(source_dir, "*.hdf5")))
    if num_demos is not None:
        files = files[:num_demos]
    if not files:
        raise SystemExit(f"no .hdf5 files found under {source_dir!r}")

    joint_names = hand_spec(hand)["joint_names"]
    dim = len(joint_names)
    ds = None
    converted, skipped = 0, []
    metadata = []
    for path in files:
        try:
            frames = extract_episode_frames(path, hand=hand)
        except RuntimeError as e:
            print(f"[converter_lerobot] skipping {path}: {e}", flush=True)
            skipped.append(path)
            continue

        if ds is None:
            img_h, img_w = frames[0]["image"].shape[:2]
            ds = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                root=root,
                features={
                    # Metadata is CHW; add_frame receives RGB HWC arrays.
                    "observation.images.head": {"dtype": "image", "shape": (3, img_h, img_w), "names": ["channels", "height", "width"]},
                    "observation.state": {"dtype": "float32", "shape": (dim,), "names": joint_names if hand == "h3" else ["state"]},
                    "action": {"dtype": "float32", "shape": (dim,), "names": joint_names if hand == "h3" else ["action"]},
                },
                use_videos=False,
            )

        for frame in frames:
            ds.add_frame({
                "observation.images.head": frame["image"],
                "observation.state": frame["state"],
                "action": frame["action"],
                "task": frame["task"],
            })
        ds.save_episode()
        metadata.append({"episode_id": converted, "task_id": repo_id,
                         "workflow_id": None, "step_id": None,
                         "step_start_frame": 0, "step_end_frame": len(frames) - 1,
                         "boundary_snapshot": None, "source_file": path})
        converted += 1

    if ds is None:
        raise SystemExit(f"no decodable episode found under {source_dir!r}; every file failed to decode")

    ds.finalize()
    Path(root).mkdir(parents=True, exist_ok=True)
    with (Path(root) / "canonical_metadata.jsonl").open("w", encoding="utf-8") as f:
        for row in metadata:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[converter_lerobot] converted {converted}/{len(files)} episodes ({len(skipped)} skipped)", flush=True)
    return ds


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_demos_dir", required=True)
    parser.add_argument("--output_root", required=True, help="Root dir for the LeRobotDataset (must not already exist).")
    parser.add_argument("--repo_id", default=None, help="Defaults to 'tianyi2/<source_demos_dir basename>'.")
    parser.add_argument("--hand", choices=("h2", "h3"), default="h2")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num_demos", type=int, default=None, help="Limit for a quick smoke run; omit for the full directory.")
    args = parser.parse_args()

    repo_id = args.repo_id or f"tianyi2/{os.path.basename(os.path.normpath(args.source_demos_dir))}"
    convert_directory_to_lerobot_dataset(
        source_dir=args.source_demos_dir, repo_id=repo_id, root=args.output_root, fps=args.fps, num_demos=args.num_demos, hand=args.hand,
    )


if __name__ == "__main__":
    main()
