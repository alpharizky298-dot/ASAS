from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


class PromptDataset(Dataset):
    def __init__(self, path: str, tokenizer: Any, max_length: int):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with Path(path).open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    text = (
                        f"### User\n{row['prompt'].strip()}\n\n"
                        f"### Assistant\n{row['response'].strip()}{tokenizer.eos_token or ''}"
                    )
                    self.rows.append(text)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.rows[index],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = item["input_ids"].clone()
        if "attention_mask" in item:
            item["labels"][item["attention_mask"] == 0] = -100
        return item


def run_training(config: dict[str, Any], data_path: str) -> None:
    model_id = config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = bool(config.get("load_in_4bit", True))
    model_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("4-bit training requires compatible bitsandbytes.") from exc
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        )
    elif config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()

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
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to: {output_dir}")
