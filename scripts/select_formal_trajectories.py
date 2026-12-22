"""Stage only the frozen training trajectories from an extracted release."""

import argparse
from download_assets import sha256_file
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        rows = json.loads(args.manifest.read_text(encoding="utf-8"))
        selected = []
        for row in rows:
            if row["split"] != "train":
                continue
            name = row["file"]
            if Path(name).name != name or not name.endswith(".hdf5"):
                raise ValueError(f"Invalid trajectory filename: {name}")
            path = args.source / name
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"SHA256 mismatch: {path}")
            selected.append(path)
        if len(selected) != 100 or len(set(selected)) != 100:
            raise ValueError("Expected 100 unique training trajectories")
        args.destination.mkdir()
        for path in selected:
            destination = args.destination / path.name
            try:
                destination.hardlink_to(path)
            except OSError:
                shutil.copyfile(path, destination)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Staged {len(selected)} verified training trajectories in {args.destination}")


if __name__ == "__main__":
    main()
