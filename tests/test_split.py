import json

import pytest

from asas.data.split import split_jsonl


def test_split_is_deterministic_and_keeps_duplicate_prompts_together(tmp_path):
    source = tmp_path / "input.jsonl"
    rows = [
        {"prompt": f"Question {i}", "response": f"Answer {i}", "source": "test"}
        for i in range(30)
    ]
    rows.append({"prompt": "  QUESTION 1 ", "response": "answer 1", "source": "duplicate"})
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    first = split_jsonl(str(source), str(tmp_path / "one"), seed=7)
    second = split_jsonl(str(source), str(tmp_path / "two"), seed=7)
    assert first == second
    assert sum(first.values()) == 30
    for name in ("train", "validation", "test"):
        assert (tmp_path / "one" / f"{name}.jsonl").read_text() == (
            tmp_path / "two" / f"{name}.jsonl"
        ).read_text()


def test_split_rejects_conflicting_duplicate_prompts(tmp_path):
    source = tmp_path / "conflict.jsonl"
    rows = [
        {"prompt": "same question", "response": "answer one"},
        {"prompt": " SAME QUESTION ", "response": "answer two"},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting duplicate prompt"):
        split_jsonl(str(source), str(tmp_path / "out"))


def test_split_rejects_invalid_ratios(tmp_path):
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps({"prompt": "Q", "response": "A"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ratios"):
        split_jsonl(str(source), str(tmp_path / "out"), train_ratio=0.9, validation_ratio=0.2)

def test_split_refuses_held_out_benchmark_data(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    row = {
        "prompt": "benchmark question",
        "response": "reference",
        "split": "held_out",
        "benchmark_version": "core-v1",
    }
    source.write_text(json.dumps(row) + "\\n", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out benchmark"):
        split_jsonl(str(source), str(tmp_path / "out"))
