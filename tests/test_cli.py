import json

import pytest

from asas.data.cli import main as validate_main
from asas.evaluation.cli import main as evaluate_main


def test_validate_cli_rejects_empty_dataset(tmp_path, monkeypatch):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["asas-data", "validate", str(path)])
    with pytest.raises(SystemExit) as exc:
        validate_main()
    assert exc.value.code == 1


def test_evaluation_cli_rejects_empty_dataset(tmp_path, monkeypatch):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["asas-eval", "--input", str(path), "--output", str(tmp_path / "result.json")],
    )
    with pytest.raises(SystemExit):
        evaluate_main()


def test_evaluation_cli_rejects_blank_prediction(tmp_path, monkeypatch):
    path = tmp_path / "eval.jsonl"
    row = {"prompt": "Question", "response": "Answer", "prediction": "  "}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["asas-eval", "--input", str(path), "--output", str(tmp_path / "result.json")],
    )
    with pytest.raises(SystemExit):
        evaluate_main()
