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
    result = {
        "records": count,
        "normalized_exact_match": score,
        "warning": "Baseline metric only; not a complete capability evaluation.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
