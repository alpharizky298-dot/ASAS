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
            except ImportError as exc:
                raise RuntimeError("4-bit loading requires a compatible bitsandbytes install.") from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)

    def generate(self, prompt: str, config: GenerationConfig | None = None) -> str:
        self.load()
        cfg = config or GenerationConfig()
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": cfg.max_new_tokens,
            "do_sample": cfg.temperature > 0,
            "top_p": cfg.top_p,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if cfg.temperature > 0:
            kwargs["temperature"] = cfg.temperature
        output = self._model.generate(**inputs, **kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
