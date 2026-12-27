import json

from asas.data.validation import validate_jsonl


def test_valid_jsonl(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"prompt": "Q", "response": "A"}) + "\n", encoding="utf-8")
    count, errors = validate_jsonl(path)
    assert count == 1
    assert errors == []


def test_invalid_jsonl(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{bad json}\n", encoding="utf-8")
    count, errors = validate_jsonl(path)
    assert count == 0
    assert errors
