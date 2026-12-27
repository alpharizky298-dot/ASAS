from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from asas.data.validation import validate_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LM with LoRA")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    count, errors = validate_jsonl(args.data)
    if errors:
        raise SystemExit("\n".join(errors))
    if count == 0:
        raise SystemExit("Training dataset contains no valid records.")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base_model = config.get("base_model") or ""
    if not base_model:
        raise SystemExit("Set base_model in the training YAML after reviewing model license.")
    try:
        from asas.training.trainer import run_training
    except ImportError as exc:
        raise SystemExit("Install training extras: pip install -e '.[training]'") from exc

    run_training(config=config, data_path=args.data)
    

if __name__ == "__main__":
    main()
