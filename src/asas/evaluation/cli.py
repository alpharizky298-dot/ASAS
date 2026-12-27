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
    if errors:
        raise SystemExit("\n".join(errors))
    records = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not all(isinstance(row.get("prediction"), str) for row in records):
        raise SystemExit("Every evaluation record must also contain a string 'prediction' field.")
    score = sum(exact_match(row["prediction"], row["response"]) for row in records) / max(count, 1)
    result = {"records": count, "normalized_exact_match": score, "warning": "Baseline metric only; not a complete capability evaluation."}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
