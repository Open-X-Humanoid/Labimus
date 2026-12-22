#!/usr/bin/env python3
"""Download and verify public Labimus assets, trajectories, and checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {
    "assets": "assets_manifest.json",
    "datasets": "datasets_manifest.json",
    "checkpoints": "checkpoints_manifest.json",
}
BASE = {
    "huggingface": "https://huggingface.co/datasets/X-Humanoid/Labimus",
    "modelscope": "https://www.modelscope.cn/datasets/X-Humanoid/Labimus",
}


def load(component: str) -> dict:
    return json.loads((ROOT / "manifests" / MANIFESTS[component]).read_text(encoding="utf-8"))


def entries(component: str, data: dict) -> list[dict]:
    if component == "assets":
        return data.get("assets", [])
    if component == "checkpoints":
        return data.get("checkpoints", [])
    if data.get("archives"):
        return data["archives"]
    return [
        {
            "path": "datasets/dataset_bundle.tar.zst",
            "sha256": data.get("sha256"),
            "huggingface_uri": data["downloads"]["huggingface"],
            "modelscope_uri": data["downloads"]["modelscope"],
        }
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_resume(uri: str, dest: Path, expected_sha256: str | None, retries: int = 4) -> None:
    if dest.is_file() and expected_sha256 and sha256_file(dest) == expected_sha256:
        print(f"CACHED {dest} (sha256 OK)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.is_file() else 0
            headers = {"User-Agent": "labimus-downloader/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(uri, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with tmp.open(mode) as out:
                    while True:
                        buf = resp.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt >= retries:
                raise SystemExit(f"Download failed after {retries} attempts for {uri}: {exc}") from exc
            wait_s = min(30, 5 * attempt)
            print(f"RETRY {attempt}/{retries} for {uri} after error: {exc} (waiting {wait_s}s)")
            time.sleep(wait_s)

    if expected_sha256:
        got = sha256_file(tmp)
        if got != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {got}")
    tmp.replace(dest)


def extract_target(comp: str, item: dict, out_root: Path) -> Path:
    if comp == "assets":
        env_root = os.environ.get("LABIMUS_ASSETS_ROOT")
        base = Path(env_root).expanduser().resolve() if env_root else (out_root / "benchmark" / "assets").resolve()
        return base
    env_data = os.environ.get("LABIMUS_DATA_ROOT")
    data_root = Path(env_data).expanduser().resolve() if env_data else (out_root / "data").resolve()
    subset = item.get("subset")
    return (data_root / subset).resolve() if subset else data_root


def safe_extract_tar_gz(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            dest = (target_dir / m.name).resolve()
            if dest != target_dir and target_dir not in dest.parents:
                raise SystemExit(f"Unsafe tar member path: {m.name}")
        try:
            tf.extractall(target_dir, filter="data")
        except TypeError:
            tf.extractall(target_dir)
    print(f"EXTRACTED {archive.name} -> {target_dir}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=BASE, default="huggingface")
    ap.add_argument("--component", choices=[*MANIFESTS, "all"], default="all")
    ap.add_argument("--task", help="Optional task name substring filter for datasets (e.g. 101_A, 106-pipetting)")
    ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--extract", action="store_true", help="Extract downloaded .tar.gz archives into target directories")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output", type=Path, default=ROOT, help="Directory for downloaded archives and default extraction base")
    args = ap.parse_args(argv)

    out_root = args.output.resolve()
    selected = list(MANIFESTS) if args.component == "all" else [args.component]
    total = 0

    for comp in selected:
        for item in entries(comp, load(comp)):
            if args.task and comp == "datasets":
                haystack = f"{item.get('task', '')} {item.get('path', '')}"
                if args.task not in haystack:
                    continue
            path = item.get("path") or f"{item.get('model', '')}/{item.get('task', '')}"
            uri = item.get(args.source + "_uri") or item.get("source_uri")
            if not uri or uri.startswith(("hf://", "ms://")):
                print(f"SKIP {comp}/{path}: hosting URI is a placeholder")
                continue
            dest = (out_root / "downloads" / path).resolve()
            if out_root not in dest.parents:
                raise SystemExit(f"Unsafe manifest path: {path}")
            expected = item.get("sha256")
            if args.verify_sha256 and not expected:
                raise SystemExit(f"No SHA256 published for {path}")
            if args.dry_run:
                ext_msg = f" (extract -> {extract_target(comp, item, out_root)})" if args.extract else ""
                print(f"PLAN {comp}: {uri} -> {dest}{ext_msg}")
                total += 1
                continue
            download_with_resume(uri, dest, expected if args.verify_sha256 else None)
            if args.extract and dest.name.endswith(".tar.gz"):
                safe_extract_tar_gz(dest, extract_target(comp, item, out_root))
            total += 1

    print(f"Processed {total} downloadable entries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
