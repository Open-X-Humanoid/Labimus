"""Join ordered atomic TianYi2 recordings into one native-replay HDF5."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


STREAMS = tuple(
    f"{root}/{key}_position_align/data"
    for root in ("master", "puppet")
    for key in ("arm_left", "arm_right", "end_effector_left", "end_effector_right")
)

def _segment_stage_mapping(task_id: str, stages: list[str]) -> dict[str, list[str]]:
    if str(task_id) != "108":
        return {stage: [stage] for stage in stages}
    layouts = {
        ("ABC",): {"ABC": ["A", "B", "C"]},
        ("A", "B"): {"A": ["A"], "B": ["B", "C"]},
        ("A", "B", "C"): {"A": ["A"], "B": ["B"], "C": ["C"]},
    }
    try:
        return layouts[tuple(stages)]
    except KeyError as exc:
        raise ValueError(
            "workflow 108 requires one complete ABC segment, legacy A/B segments, "
            "or separate A/B/C segments"
        ) from exc


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(dataset) -> str:
    value = dataset[()]
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def concatenate_workflow(rows, destination, *, task_id: str, hand: str) -> dict:
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    stages = [str(row["stage"]).upper() for row in rows]
    if not stages or stages != sorted(stages) or len(set(stages)) != len(stages):
        raise ValueError("workflow requires unique ordered stages")
    segment_stage_mapping = _segment_stage_mapping(task_id, stages)
    single_complete_recording = str(task_id) == "108" and stages == ["ABC"]
    acquisition_mode = ("single_complete_recording" if single_complete_recording
                        else "ordered_posthoc_concat")
    physically_continuous_verified = single_complete_recording
    fingers = {"h2": 6, "h3": 21}.get(hand)
    if fingers is None:
        raise ValueError("hand must be h2 or h3")
    widths = (7, 7, fingers, fingers) * 2
    chunks = {name: [] for name in STREAMS}
    images, provenance, offset, instruction = [], [], 0, None
    for stage, row in zip(stages, rows, strict=True):
        source = Path(row["path"]).resolve()
        source_hash = _sha(source)
        if row.get("sha256") and row["sha256"] != source_hash:
            raise ValueError(f"source hash mismatch: {source}")
        with h5py.File(source, "r") as demo:
            frame_count = None
            for name, width in zip(STREAMS, widths, strict=True):
                if name not in demo:
                    raise ValueError(f"missing workflow stream: {name}")
                data = np.asarray(demo[name])
                if data.ndim != 2 or data.shape[1] != width or not np.isfinite(data).all():
                    raise ValueError(f"invalid workflow stream: {name} {data.shape}")
                frame_count = data.shape[0] if frame_count is None else frame_count
                if data.shape[0] != frame_count:
                    raise ValueError("workflow streams have unequal lengths")
                chunks[name].append(data)
            if frame_count is None or frame_count < 2:
                raise ValueError("workflow segment is empty")
            image_ds = demo["camera_observations/color_images/camera_head"]
            if len(image_ds) != frame_count:
                raise ValueError("workflow image count mismatch")
            images.extend(np.asarray(value, dtype=np.uint8) for value in image_ds)
            current_instruction = _text(demo["metadata/language_instruction"])
            if instruction is not None and current_instruction != instruction:
                raise ValueError("workflow instruction mismatch")
            instruction = current_instruction
        provenance.append({"stage": stage,
                           "evaluation_stages": segment_stage_mapping[stage],
                           "start_frame": offset,
                           "end_frame_exclusive": offset + frame_count,
                           "source_path": str(source), "source_sha256": source_hash})
        offset += frame_count
    destination.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(destination, "x") as demo:
        for name in STREAMS:
            demo.create_dataset(name, data=np.concatenate(chunks[name], axis=0))
        image_ds = demo.create_dataset("camera_observations/color_images/camera_head", (offset,),
                                       dtype=h5py.vlen_dtype(np.dtype("uint8")))
        for index, image in enumerate(images):
            image_ds[index] = image
        demo.create_dataset("metadata/language_instruction", data=instruction)
        demo.create_dataset("metadata/trajectory_length", data=offset)
        demo.create_dataset("metadata/tianyi2_task_params/atomic_task", data=str(task_id))
        demo.create_dataset("metadata/stage_boundaries_json", data=json.dumps(provenance, ensure_ascii=False))
        demo.create_dataset("metadata/segment_stage_mapping_json",
                            data=json.dumps(segment_stage_mapping, ensure_ascii=False))
        demo.create_dataset("metadata/acquisition_mode", data=acquisition_mode)
        demo.create_dataset("metadata/physically_continuous_verified",
                            data=physically_continuous_verified)
    return {"task_id": str(task_id), "hand": hand, "frames": offset,
            "boundary_frames": [item["end_frame_exclusive"] for item in provenance[:-1]],
            "sources": provenance, "segment_stage_mapping": segment_stage_mapping,
            "acquisition_mode": acquisition_mode,
            "physically_continuous_verified": physically_continuous_verified,
            "output": str(destination), "sha256": _sha(destination)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--hand", required=True, choices=("h2", "h3"))
    parser.add_argument("--stage", action="append", required=True, metavar="ID=HDF5")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    rows = []
    for value in args.stage:
        stage, separator, path = value.partition("=")
        if not separator:
            parser.error("--stage must be ID=HDF5")
        rows.append({"stage": stage, "path": path})
    report = concatenate_workflow(rows, args.out, task_id=args.task_id, hand=args.hand)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
