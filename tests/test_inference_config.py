import math

import pytest

from asas.inference.engine import GenerationConfig, InferenceEngine


def test_generation_config_defaults_are_valid():
    config = GenerationConfig()
    assert config.max_new_tokens == 512
    assert config.temperature == 0.7
    assert config.top_p == 0.9


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "10"])
def test_generation_config_rejects_invalid_max_new_tokens(value):
    with pytest.raises((ValueError, TypeError)):
        GenerationConfig(max_new_tokens=value)


@pytest.mark.parametrize("value", [-0.1, 2.1, math.nan, math.inf, "0.5"])
def test_generation_config_rejects_invalid_temperature(value):
    with pytest.raises(ValueError):
        GenerationConfig(temperature=value)


@pytest.mark.parametrize("value", [0, -0.1, 1.1, math.nan, math.inf, "0.9"])
def test_generation_config_rejects_invalid_top_p(value):
    with pytest.raises(ValueError):
        GenerationConfig(top_p=value)


def test_inference_engine_accepts_revision():
    engine = InferenceEngine("Qwen/Qwen3-4B", revision="main")
    assert engine.revision == "main"


@pytest.mark.parametrize("prompt", ["", "   ", None])
def test_generate_rejects_empty_prompt_before_loading(prompt):
    engine = InferenceEngine("Qwen/Qwen3-4B")
    with pytest.raises(ValueError, match="prompt"):
        engine.generate(prompt)


@pytest.mark.parametrize("dtype", ["invalid", "float64", ""])
def test_inference_engine_rejects_unsupported_torch_dtype(dtype):
    with pytest.raises(ValueError, match="torch_dtype"):
        InferenceEngine("Qwen/Qwen3-4B", torch_dtype=dtype)
