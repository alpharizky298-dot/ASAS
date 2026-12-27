from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from asas.data.validation import validate_jsonl


class PromptDataset(Dataset):
    """Chat-formatted SFT data with loss applied to assistant tokens only."""

    def __init__(self, path: str, tokenizer: Any, max_length: int):
        self.rows: list[dict[str, torch.Tensor]] = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = str(row["prompt"]).strip()
                response = str(row["response"]).strip()
                if not prompt or not response:
                    raise ValueError(f"Empty prompt/response at JSONL line {line_number}")

                prompt_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                full_ids = tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ],
                    tokenize=True,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                prompt_len = min(len(prompt_ids), len(full_ids))
                if full_ids[:prompt_len] != prompt_ids[:prompt_len]:
                    raise ValueError(
                        f"Chat-template prompt prefix mismatch at JSONL line {line_number}; "
                        "cannot safely mask assistant-only labels."
                    )
                if len(full_ids) > max_length:
                    response_ids = full_ids[prompt_len:]
                    # Keep the beginning of the assistant answer; trim prompt from the left.
                    response_keep = min(len(response_ids), max_length)
                    prompt_keep = max_length - response_keep
                    full_ids = full_ids[max(0, prompt_len - prompt_keep):prompt_len] + response_ids[:response_keep]
                    prompt_len = min(prompt_keep, len(full_ids))
                if len(full_ids) <= prompt_len:
                    raise ValueError(
                        f"Response was truncated away at JSONL line {line_number}; "
                        "increase max_length or shorten the prompt."
                    )
                input_ids = torch.tensor(full_ids, dtype=torch.long)
                labels = input_ids.clone()
                labels[:prompt_len] = -100
                self.rows.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                        "labels": labels,
                    }
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.rows[index]


class AssistantOnlyCollator:
    """Pads inputs while preserving assistant-only labels."""

    def __init__(self, tokenizer: Any):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].shape[0] for item in features)
        batch_size = len(features)
        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        for index, item in enumerate(features):
            length = item["input_ids"].shape[0]
            input_ids[index, :length] = item["input_ids"]
            attention_mask[index, :length] = item["attention_mask"]
            labels[index, :length] = item["labels"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def run_training(
    config: dict[str, Any], data_path: str, resume_from_checkpoint: str | None = None
) -> None:
    record_count, validation_errors = validate_jsonl(data_path)
    if validation_errors or record_count == 0:
        details = "\n".join(validation_errors) if validation_errors else "Training dataset contains no valid records."
        raise ValueError(details)

    # Keep benchmark/test material out of optimization data even if passed by mistake.
    with Path(data_path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "held_out" or row.get("benchmark_version"):
                raise ValueError(
                    f"Refusing to train on held-out benchmark data at line {line_number}."
                )

    model_id = config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = bool(config.get("load_in_4bit", True))
    if use_4bit and not torch.cuda.is_available():
        raise RuntimeError("QLoRA 4-bit training requires a CUDA GPU. Select a GPU runtime in Colab.")
    model_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("4-bit training requires compatible bitsandbytes.") from exc
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        )
    elif config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()

    model.config.use_cache = False
    lora = config.get("lora", {})
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora.get("r", 8)),
            lora_alpha=int(lora.get("alpha", 16)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    dataset = PromptDataset(data_path, tokenizer, int(config.get("max_length", 512)))
    if len(dataset) == 0:
        raise ValueError("No training records found.")
    output_dir = str(config.get("output_dir", "adapters/asas-lora"))
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=float(config.get("num_train_epochs", 1)),
        learning_rate=float(config.get("learning_rate", 1e-4)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 8)),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        logging_steps=int(config.get("logging_steps", 5)),
        save_steps=int(config.get("save_steps", 50)),
        max_steps=int(config.get("max_steps", -1)),
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=AssistantOnlyCollator(tokenizer),
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to: {output_dir}")
