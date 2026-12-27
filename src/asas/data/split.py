from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from asas.evaluation.metrics import normalize
from asas.data.validation import validate_jsonl


def split_jsonl(
    input_path: str,
    output_dir: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, int]:
    test_ratio = 1.0 - train_ratio - validation_ratio
    if not (0 < train_ratio < 1 and 0 < validation_ratio < 1 and test_ratio > 0):
        raise ValueError("Ratios must be positive and sum to 1.0 or less.")

    count, errors = validate_jsonl(input_path)
    if errors or count == 0:
        raise ValueError("\n".join(errors) if errors else "Dataset is empty.")

    records: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for line_number, line in enumerate(Path(input_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "held_out" or row.get("benchmark_version"):
            raise ValueError(
                f"Refusing to split held-out benchmark data at line {line_number}; "
                "benchmark records must never enter training datasets."
            )
        key = normalize(row["prompt"])
        response = normalize(row["response"])
        if key in seen:
            if seen[key] != response:
                raise ValueError(
                    f"Conflicting duplicate prompt at line {line_number}; "
                    "resolve it before splitting to prevent leakage."
                )
            continue
        seen[key] = response
        records.append(row)

    buckets: dict[str, list[dict[str, Any]]] = {
        "train": [], "validation": [], "test": []
    }
    for row in records:
        key = normalize(row["prompt"])
        digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
        point = int(digest[:16], 16) / 0xFFFFFFFFFFFFFFFF
        if point < train_ratio:
            split = "train"
        elif point < train_ratio + validation_ratio:
            split = "validation"
        else:
            split = "test"
        row["split"] = split
        buckets[split].append(row)

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, items in buckets.items():
        destination = target / f"{name}.jsonl"
        destination.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
            encoding="utf-8",
        )
    return {name: len(items) for name, items in buckets.items()}
