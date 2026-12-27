import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = ("prompt", "response")


def validate_jsonl(path: str | Path) -> tuple[int, list[str]]:
    file_path = Path(path)
    errors: list[str] = []
    count = 0
    if not file_path.exists():
        return 0, [f"File not found: {file_path}"]
    with file_path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                item: Any = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_number}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(item, dict):
                errors.append(f"Line {line_number}: each record must be a JSON object")
                continue
            missing = [field for field in REQUIRED_FIELDS if not isinstance(item.get(field), str) or not item[field].strip()]
            if missing:
                errors.append(f"Line {line_number}: missing/non-empty string fields: {', '.join(missing)}")
                continue
            count += 1
    return count, errors
