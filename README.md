# ASAS AI

**Building Intelligence Beyond Boundaries.**

ASAS is an open-source AI engineering project for a general-purpose assistant, with focused development and evaluation in mathematics, physics, science, programming, and everyday reasoning.

## Compute target: Google Colab

ASAS is designed to be developed and tested in **Google Colab**, including constrained GPU sessions. The project does not require training a foundation model from scratch.

- **Default starting point:** a 4B-class pretrained model, loaded in 4-bit for inference and QLoRA experiments.
- **Optional upgrade:** an 8B-class model only when the assigned GPU has enough memory.
- **Training strategy:** parameter-efficient LoRA/QLoRA, short context lengths, small batches, gradient checkpointing, and resumable checkpoints.
- **Fallback:** CPU smoke tests and smaller-model tests when a GPU is unavailable.

Google Colab does not guarantee a particular GPU or uninterrupted runtime; available hardware and usage limits vary. Always inspect the runtime before selecting a model or launching training.

### Initial base-model candidate

The first candidate for evaluation is **Qwen/Qwen3-4B** (Apache-2.0 model card). It is a pretrained 4B-parameter model, not an ASAS-trained model. The exact model revision, license, tokenizer, memory use, and benchmark performance must be recorded before an ASAS release.

An 8B model is an optional experiment, not the baseline requirement. Do not assume it will fit every Colab GPU.

> **Current status:** ASAS is an engineering foundation, not a newly pretrained foundation model. It integrates a separately licensed pretrained model and provides ASAS-owned inference, data validation, fine-tuning, and evaluation tooling.

## Core principles

- General-purpose assistant capabilities, with dedicated math and physics evaluation.
- Hybrid development: pretrained foundation model + curated data + parameter-efficient adaptation.
- Configurable model ID and quantization; no model weights committed to Git.
- Dataset provenance, license review, reproducible experiments, and safety checks.
- Honest capability reporting based on measured evaluation results.

## Architecture

```text
Client -> FastAPI -> ASAS inference interface -> selected pretrained model
                         |
          +--------------+----------------+
          |              |                |
      Data tools     LoRA/QLoRA        Evaluation
```

## Quick start

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/alpharizky298-dot/ASAS.git
cd ASAS
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
```

Set `ASAS_MODEL_ID` in `.env` to a model you are permitted to use. The repository intentionally does not silently download model weights.

Start in API dry-run mode (no model download):

```bash
ASAS_DRY_RUN=true asas-api
```

Then open `http://127.0.0.1:8000/docs`. Use `GET /health` and `POST /v1/chat`.

**Deployment security:** the API currently has no authentication, per-user quotas, or rate limiting. Keep the default `127.0.0.1` bind for local use. Do not expose it publicly or set `ASAS_HOST=0.0.0.0` on an untrusted network until authentication, TLS termination, request throttling, and abuse monitoring are implemented.

For real inference, set `ASAS_DRY_RUN=false`, provide `ASAS_MODEL_ID`, install the optional model dependencies, and ensure the assigned runtime has sufficient memory.

## Google Colab workflow

Start with the ready-to-run [ASAS Colab notebook](notebooks/ASAS_Colab.ipynb) (open the file on GitHub, then choose **Open in Colab** or download it and upload to Colab). It checks the runtime, runs a 4-bit inference smoke test, validates a small JSONL dataset, and attempts a two-step QLoRA pipeline check. The two-step run is only a pipeline test, not useful final training.

1. Open the notebook and select a GPU runtime if available.
2. Run `nvidia-smi` and inspect the reported GPU and memory.
3. Start with the 4B candidate and a short context length.
4. Run the inference smoke test before preparing datasets or fine-tuning.
5. Use QLoRA for adaptation; save checkpoints to persistent storage because Colab runtimes can disconnect.
6. Record GPU type, peak memory, runtime duration, model revision, and experiment configuration.

Do not assume that a Colab session will always provide the same GPU. Reduce context length, batch size, or model size when memory is insufficient.

## Dataset format

JSONL, one record per line:

```json
{"prompt":"Explain the Pythagorean theorem.","response":"In a right triangle...","source":"dataset-name","license":"CC-BY-4.0"}
```

Validate and create deterministic prompt-grouped splits:

```bash
asas-data validate data/sample.jsonl
asas-data split data/curated.jsonl --output-dir data/splits --seed 42
```

The splitter deduplicates identical normalized prompts, rejects conflicting duplicate prompts, and keeps each prompt in only one split. It refuses files marked as held-out benchmarks. Small datasets can produce an empty split; inspect the counts and use a sufficiently large, representative dataset before training.

Only use datasets you have permission to process. Preserve source URLs, license evidence, collection dates, and filtering notes. Do not include private or sensitive personal data.

## LoRA/QLoRA fine-tuning

Install training extras with `pip install -e ".[training,dev]"`. Review `configs/training.yaml`, then run:

```bash
asas-train --config configs/training.yaml --data data/train.jsonl
```

Resume from a saved Hugging Face Trainer checkpoint after an interrupted run:

```bash
asas-train --config configs/training.yaml --data data/train.jsonl --resume-from-checkpoint adapters/asas-lora/checkpoint-50
```

Use the exact checkpoint directory created by the same run/configuration. Checkpoints and adapters are ignored by Git and should be stored on persistent storage (for example, Google Drive in Colab).

Fine-tuning has different memory requirements from inference. Start with a small dataset, short sequence length, batch size 1, and gradient checkpointing. Do not start a long run until the smoke test and validation checks pass.

## Evaluation and tests

```bash
asas-eval --input data/eval.jsonl --output reports/eval.json
pytest
```

The included evaluator reports normalized exact match overall and by domain. The starter [core-v1 benchmark](data/benchmarks/README.md) contains 18 held-out math, physics, and general questions. It is only a smoke benchmark; do not use its small sample to claim model capability. Benchmark records are blocked from the training pipeline.

## Roadmap

- [x] Modular Python package and API foundation
- [x] Configurable inference adapter and dry-run mode
- [x] Dataset JSONL validation
- [x] LoRA fine-tuning entry point
- [x] Baseline evaluation CLI and automated tests
- [ ] Validate the 4B candidate in a real Colab GPU session
- [x] Add a Colab inference and QLoRA smoke-test notebook
- [ ] Verify QLoRA smoke test on an actual Colab GPU
- [x] Add explicit QLoRA checkpoint-resume support
- [ ] Verify checkpoint resume on an actual Colab GPU
- [ ] Improve memory-aware batch/context fallback
- [ ] Build audited math, physics, and general-purpose datasets
- [ ] Establish reproducible benchmark baselines
- [ ] Train and publish adapter experiment cards
- [ ] Test optional 8B configuration on suitable hardware

## Model and dataset licensing

The repository license applies to repository code only. Base models and datasets have their own licenses, access rules, and use restrictions. Review each model card and dataset card before downloading, training, or redistributing anything.

## Responsible use

Model outputs can be wrong, incomplete, or unsafe. Verify important information independently. Do not use ASAS as the sole basis for medical, legal, financial, or other high-impact decisions.
