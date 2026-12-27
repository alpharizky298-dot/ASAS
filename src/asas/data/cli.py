import argparse
from asas.data.validation import validate_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ASAS JSONL datasets")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("path")
    args = parser.parse_args()
    count, errors = validate_jsonl(args.path)
    print(f"Valid records: {count}")
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
