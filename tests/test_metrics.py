from asas.evaluation.metrics import exact_match, normalize


def test_normalize_whitespace_and_case():
    assert normalize("  Hello   WORLD ") == "hello world"


def test_exact_match():
    assert exact_match("Answer 42", "answer 42") == 1.0
    assert exact_match("42", "43") == 0.0


import json

from asas.evaluation.cli import main


def test_evaluation_reports_domain_scores(tmp_path, monkeypatch):
    source = tmp_path / "predictions.jsonl"
    output = tmp_path / "result.json"
    rows = [
        {"prompt": "2+2?", "response": "4", "prediction": "4", "domain": "math"},
        {"prompt": "SI energy?", "response": "joule", "prediction": "Joule", "domain": "physics"},
        {"prompt": "Capital of Japan?", "response": "Tokyo", "prediction": "Osaka", "domain": "general"},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["asas-eval", "--input", str(source), "--output", str(output)])
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["records"] == 3
    assert result["by_domain"]["math"]["normalized_exact_match"] == 1.0
    assert result["by_domain"]["physics"]["normalized_exact_match"] == 1.0
    assert result["by_domain"]["general"]["normalized_exact_match"] == 0.0
