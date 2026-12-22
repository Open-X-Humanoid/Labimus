"""Assemble released workflow segments without changing their joint or JPEG payloads."""

from contextlib import ExitStack
from pathlib import Path
import re

from labimus.dataset.release_manifest import inspect_source


STAGES = {"101long": "ABCDE", "106long": "ABCD"}
JOINT_FIELDS = (
    "arm_left_position_align", "end_effector_left_position_align",
    "arm_right_position_align", "end_effector_right_position_align",
)


def group_segments(source, task):
    stages = STAGES[task]
    prefix = task[:3]
    pattern = re.compile(rf"(b{prefix}\d{{3}})_([{stages}])-(.+)\.hdf5")
    groups = {}
    for path in sorted(Path(source).glob("*.hdf5")):
        match = pattern.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected {task} segment name: {path.name}")
        layout, stage, _ = match.groups()
        group = groups.setdefault(layout, {})
        if stage in group:
            raise ValueError(f"Select one take for {layout}, stage {stage}")
        group[stage] = path
    if not groups:
        raise ValueError("No workflow segments found")
    for layout, group in groups.items():
        if set(group) != set(stages):
            raise ValueError(f"Incomplete workflow {layout}: missing {sorted(set(stages) - set(group))}")
    return {layout: [group[stage] for stage in stages] for layout, group in groups.items()}


def assemble(source, output, task, profile):
    import h5py
    import json
    import numpy as np

    grouped = group_segments(source, task)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for layout, paths in grouped.items():
        rows = [inspect_source(p, task_name=profile["task_name"],
                               scene_component=profile["scene_component"], hand=profile["hand"])
                for p in paths]
        for stage, row in zip(STAGES[task], rows, strict=True):
            if row["layout_id"] not in (layout, f"{layout}_{stage}"):
                raise ValueError(f"Source layout does not match filename: {row['file']}")
        if len({row["source_instruction"] for row in rows}) != 1:
            raise ValueError(f"Instruction changes between stages of {layout}")
        offsets = np.cumsum([0, *(row["frames_raw"] for row in rows)]).tolist()
        frames = offsets[-1]
        clock = (np.arange(frames, dtype=np.int64) * 1000) // 30
        with ExitStack() as stack:
            inputs = [stack.enter_context(h5py.File(path, "r")) for path in paths]
            if any("metadata/camera_encoding_contract" in f for f in inputs):
                raise ValueError(f"Explicit camera encoding requires separate review for {layout}")
            suffix = paths[0].name.split("-", 1)[1]
            target = stack.enter_context(h5py.File(output / f"{layout}-{suffix}", "x"))
            inputs[0].copy("metadata", target)
            meta = target["metadata"]
            for key in ("sim_assets", "trajectory_length"):
                del meta[key]
            meta.create_dataset("sim_assets", data=layout)
            meta.create_dataset("trajectory_length", data=frames)
            boundary = [{"stage": stage, "start_frame": offsets[i],
                         "end_frame_exclusive": offsets[i + 1], "sha256": row["sha256"]}
                        for i, (stage, row) in enumerate(zip(STAGES[task], rows, strict=True))]
            meta.create_dataset("public_workflow_assembly", data=json.dumps({
                "stages": boundary, "physically_continuous_verified": False,
                "timestamp_semantics": "synthetic_30hz_ms",
                "boundary_next_state_action_indices": [offset - 1 for offset in offsets[1:-1]],
                "boundary_action_policy": "unmasked_next_state",
            }))
            target.create_dataset("camera_color_channel/camera_head", data="bgr")
            target.create_dataset("camera_observations/timestamp", data=clock)
            image_key = "camera_observations/color_images/camera_head"
            head = target.create_dataset(image_key, (frames,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for i, f in enumerate(inputs):
                for j, image in enumerate(f[image_key]):
                    head[offsets[i] + j] = (np.frombuffer(image, dtype=np.uint8)
                                            if isinstance(image, bytes) else np.asarray(image, dtype=np.uint8))
            for stream in ("master", "puppet"):
                for field in JOINT_FIELDS:
                    key = f"{stream}/{field}"
                    target.create_dataset(f"{key}/data", data=np.concatenate([f[f"{key}/data"][()] for f in inputs]))
                    target.create_dataset(f"{key}/timestamp", data=clock)
    return output
