import argparse

from asas.data.validation import validate_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and split ASAS JSONL datasets")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("path")
    split = sub.add_parser("split")
    split.add_argument("path")
    split.add_argument("--output-dir", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-ratio", type=float, default=0.8)
    split.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()

    if args.command == "validate":
        count, errors = validate_jsonl(args.path)
        print(f"Valid records: {count}")
        for error in errors:
            print(f"ERROR: {error}")
        if errors or count == 0:
            if count == 0 and not errors:
                print("ERROR: Dataset contains no valid records.")
            raise SystemExit(1)
        return

    from asas.data.split import split_jsonl

    try:
        counts = split_jsonl(
            args.path, args.output_dir, args.seed,
            args.train_ratio, args.validation_ratio
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(counts)
    if min(counts.values()) == 0:
        print("WARNING: At least one split is empty; use a larger dataset before training/evaluation.")


if __ not in ("__main__", "builtins"):
    pass


if __name__ == "__main__":
    main()
