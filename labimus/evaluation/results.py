"""Crash-safe episode JSONL and aggregate CSV writer."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


def finalize_episode_records(jsonl_path: str | Path, csv_path: str | Path) -> list[dict[str, Any]]:
    """Export the recorded rows unchanged so JSON, JSONL and CSV agree.

    Telemetry belongs in the episode recorder. Missing inference measurements
    from direct compatibility policies must not become CSV-only columns.
    """
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    EvaluationResultWriter(jsonl_path, csv_path).finalize(rows)
    return rows


class EvaluationResultWriter:
    def __init__(self, jsonl_path: str | Path, csv_path: str | Path | None = None) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.csv_path = Path(csv_path) if csv_path is not None else self.jsonl_path.with_suffix(".csv")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows: list[dict[str, Any]] = []

    def write_episode(self, row: dict[str, Any]) -> None:
        self._rows.append(dict(row))
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finalize(self, rows: Iterable[dict[str, Any]] | None = None) -> None:
        all_rows = list(rows) if rows is not None else self._rows
        if not all_rows:
            return
        keys = list(dict.fromkeys(k for row in all_rows for k in row))
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()} for row in all_rows)
