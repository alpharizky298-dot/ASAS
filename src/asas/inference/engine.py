from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError("temperature must be a number between 0 and 2.")
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be finite and between 0 and 2.")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise ValueError("top_p must be a number in the interval (0, 1].")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be finite and in the interval (0, 1].")


class InferenceEngine:
    """Lazy-loading adapter for a compatible Hugging Face causal language model."""

    def __init__(
        self,
        model_id: str,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        revision: str | None = None,
        torch_dtype: str = "auto",
    ):
        if torch_dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("torch_dtype must be auto, float16, bfloat16, or float32.")
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device_map = device_map
        self.revision = revision
        self.torch_dtype = torch_dtype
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
        if self.revision:
            kwargs["revision"] = self.revision
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        kwargs["torch_dtype"] = dtype_map[self.torch_dtype]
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

        tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if self.revision:
            tokenizer_kwargs["revision"] = self.revision
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tokenizer_kwargs)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        cfg = config or GenerationConfig()
        self.load()
        import torch

        messages = [{"role": "user", "content": prompt}]

        # Render the chat template to plain text first. Tokenize it in a separate
        # call so Transformers never has to infer tensor shapes from BatchEncoding.
        rendered_prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = self._tokenizer(
            rendered_prompt,
            return_tensors="pt",
            return_attention_mask=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids)
        input_ids = input_ids.to(self._model.device)

        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._model.device)

        generation_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": cfg.max_new_tokens,
            "do_sample": cfg.temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if attention_mask is not None:
            generation_kwargs["attention_mask"] = attention_mask
        if cfg.temperature > 0:
            generation_kwargs["temperature"] = cfg.temperature
            generation_kwargs["top_p"] = cfg.top_p

        with torch.inference_mode():
            output = self._model.generate(**generation_kwargs)
        new_tokens = output[0, input_ids.shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
