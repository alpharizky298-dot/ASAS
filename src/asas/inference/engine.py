from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9


class InferenceEngine:
    """Lazy-loading adapter for a compatible Hugging Face causal language model."""

    def __init__(self, model_id: str, load_in_4bit: bool = True, device_map: str = "auto"):
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device_map = device_map
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        if self.loaded:
            return
        if not self.model_id:
            raise RuntimeError("ASAS_MODEL_ID is empty. Configure a permitted model first.")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install model dependencies: pip install -e '.[model]'") from exc

        kwargs: dict[str, Any] = {"device_map": self.device_map, "trust_remote_code": False}
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit loading requires compatible bitsandbytes. Install the model extras."
                ) from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        self.load()
        cfg = config or GenerationConfig()
        messages = [{"role": "user", "content": prompt}]

        # Request a BatchEncoding explicitly, then extract its tensor fields.
        # BatchEncoding itself has no .shape attribute; input_ids does.
        encoded = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoded["input_ids"]
        if not isinstance(input_ids, __import__("torch").Tensor):
            input_ids = __import__("torch").as_tensor(input_ids)
        input_ids = input_ids.to(self._model.device)

        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._model.device)

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": cfg.max_new_tokens,
            "do_sample": cfg.temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if cfg.temperature > 0:
            kwargs["temperature"] = cfg.temperature
            kwargs["top_p"] = cfg.top_p

        with __import__("torch").inference_mode():
            output = self._model.generate(**kwargs)
        new_tokens = output[0, input_ids.shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
