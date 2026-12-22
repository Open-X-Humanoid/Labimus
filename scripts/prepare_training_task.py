"""Create model-independent training inputs for a published HDF5 task."""

import argparse
import json
from pathlib import Path

from labimus.dataset import release_manifest


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    profiles = json.loads((root / "training/formal/release_tasks.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=profiles)
    parser.add_argument("--source", required=True, type=Path, help="QC-passed trajectory directory")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--train", required=True, type=int)
    parser.add_argument("--val", default=0, type=int)
    parser.add_argument("--image-decode", required=True, choices=(
        "opencv_bgr_to_rgb", "legacy_cv2_payload_as_sensor_rgb",
    ))
    parser.add_argument("--training-order", type=Path)
    parser.add_argument("--assemble-workflow", action="store_true")
    args = parser.parse_args()

    profile = dict(profiles[args.task])
    del profile["download_task"]
    name = f"labimus_{args.task}_{profile['acquisition_mode']}"
    manifest = args.work / f"{name}.json"
    dataset = args.work / name
    source = args.source
    if args.task in {"101long", "106long"}:
        if not args.assemble_workflow:
            parser.error("Use --assemble-workflow to combine released stages before conversion")
        from labimus.dataset.assemble_release_workflow import assemble
        source = assemble(source, args.work / f"{name}_assembled" / "通过", args.task, profile)
    elif args.assemble_workflow:
        parser.error("--assemble-workflow applies to 101long and 106long")
    release_manifest.freeze(
        source, manifest, dataset_id=name, train=args.train, val=args.val,
        image_decode=args.image_decode, training_order=args.training_order, **profile,
    )
    release_manifest.snapshot(manifest, dataset)
    print(dataset)


if __name__ == "__main__":
    main()
