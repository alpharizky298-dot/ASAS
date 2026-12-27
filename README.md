# ASAS AI

**Building Intelligence Beyond Boundaries.**

ASAS is an open-source AI engineering project for a general-purpose assistant, with focused development and evaluation in mathematics, physics, science, programming, and everyday reasoning.

## Model size target

ASAS targets **approximately 10 GB for the downloadable model-weight files**. This is a storage target, not a RAM/VRAM requirement or a guarantee that every 10 GB model will fit a particular device.

The initial deployment strategy is to evaluate compatible pretrained models in the roughly 10–14B parameter class using 4-bit quantization. Actual download size depends on architecture, quantization format, tokenizer, metadata, and packaging. The chosen model ID remains configurable; no weights are bundled in this Git repository.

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
      Data tools     LoRA training     Evaluation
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

Set `ASAS_MODEL_ID` in `.env` to a model you are permitted to use. The repository intentionally does not silently download multi-gigabyte weights.

Start in API dry-run mode (no model download):

```bash
ASAS_DRY_RUN=true asas-api
```

Then open `http://127.0.0.1:8000/docs`. Use `GET /health` and `POST /v1/chat`.

For real inference, set `ASAS_DRY_RUN=false`, provide `ASAS_MODEL_ID`, install the optional model dependencies, and ensure the machine has sufficient memory and compatible hardware.

## Dataset format

JSONL, one record per line:

```json
{"prompt":"Explain the Pythagorean theorem.","response":"In a right triangle...","source":"dataset-name","license":"CC-BY-4.0"}
```

Validate:

```bash
asas-data validate data/sample.jsonl
```

Only use datasets you have permission to process. Preserve source URLs, license evidence, collection dates, and filtering notes. Do not include private or sensitive personal data.

## LoRA fine-tuning

Install training extras with `pip install -e ".[training,dev]"`. Review `configs/training.yaml`, then run:

```bash
asas-train --config configs/training.yaml --data data/train.jsonl
```

Fine-tuning requires suitable compute. Quantized inference and LoRA training have different memory requirements; a 10 GB weight file does not imply that training fits into 10 GB of RAM or VRAM.

## Evaluation and tests

```bash
asas-eval --input data/eval.jsonl --output reports/eval.json
pytest
```

The included evaluator is a basic normalized exact-match baseline, not a complete measure of reasoning or intelligence. Add carefully designed math, physics, general reasoning, factuality, and safety benchmarks before publishing capability claims.

## Roadmap

- [x] Modular Python package and API foundation
- [x] Configurable inference adapter and dry-run mode
- [x] Dataset JSONL validation
- [x] LoRA fine-tuning entry point
- [x] Baseline evaluation CLI and automated tests
- [ ] Select the first base model after license, download-size, and hardware review
- [ ] Build audited math, physics, and general-purpose datasets
- [ ] Establish reproducible benchmark baselines
- [ ] Train and publish adapter experiment cards
- [ ] Optimize deployment and monitoring

## Model and dataset licensing

The repository license applies to repository code only. Base models and datasets have their own licenses, access rules, and use restrictions. Review each model card and dataset card before downloading, training, or redistributing anything.

## Responsible use

Model outputs can be wrong, incomplete, or unsafe. Verify important information independently. Do not use ASAS as the sole basis for medical, legal, financial, or other high-impact decisions.
