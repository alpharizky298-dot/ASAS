from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from asas.data.validation import validate_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a causal LM with LoRA")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to a Trainer checkpoint directory to resume from.",
    )
    args = parser.parse_args()

    count, errors = validate_jsonl(args.data)
    if errors or count == 0:
        details = "\n".join(errors) if errors else "Training dataset contains no valid records."
        raise SystemExit(details)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit("Training config must be a YAML mapping.")
    base_model = config.get("base_model") or ""
    if not base_model:
        raise SystemExit("Set base_model in the training YAML after reviewing model license.")

    from asas.training.trainer import run_training

    run_training(
        config=config,
        data_path=args.data,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
