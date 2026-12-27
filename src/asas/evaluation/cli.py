import argparse
import json
from pathlib import Path

from asas.data.validation import validate_jsonl
from asas.evaluation.metrics import exact_match


def main() -> None:
    parser = argparse.ArgumentParser(description="Score predictions stored in JSONL")
    parser.add_argument("--input", required=True, help="JSONL with prompt, response, and prediction")
    parser.add_argument("--output", default="reports/eval.json")
    args = parser.parse_args()
    count, errors = validate_jsonl(args.input)
    if errors or count == 0:
        details = "\n".join(errors) if errors else "Evaluation dataset contains no records."
        raise SystemExit(details)
    records = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    invalid_predictions = [
        index + 1 for index, row in enumerate(records)
        if not isinstance(row.get("prediction"), str) or not row["prediction"].strip()
    ]
    if invalid_predictions:
        raise SystemExit(
            "Every evaluation record must contain a non-empty string 'prediction'. "
            f"Invalid record indexes: {invalid_predictions}"
        )
    score = sum(exact_match(row["prediction"], row["response"]) for row in records) / count
    domain_scores: dict[str, dict[str, float | int]] = {}
    for row in records:
        domain = str(row.get("domain", "unspecified")).strip().lower() or "unspecified"
        bucket = domain_scores.setdefault(domain, {"records": 0, "exact_matches": 0})
        bucket["records"] += 1
        bucket["exact_matches"] += int(exact_match(row["prediction"], row["response"]))
    for bucket in domain_scores.values():
        bucket["normalized_exact_match"] = bucket["exact_matches"] / bucket["records"]
    result = {
        "records": count,
        "normalized_exact_match": score,
        "by_domain": domain_scores,
        "warning": (
            "Exact match is a strict baseline. It does not measure reasoning quality, "
            "partial correctness, calibration, or factuality."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
