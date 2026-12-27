from asas.evaluation.metrics import exact_match, normalize


def test_normalize_whitespace_and_case():
    assert normalize("  Hello   WORLD ") == "hello world"


def test_exact_match():
    assert exact_match("Answer 42", "answer 42") == 1.0
    assert exact_match("42", "43") == 0.0
