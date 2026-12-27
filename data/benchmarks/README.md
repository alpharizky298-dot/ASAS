# ASAS Core Benchmark v1

This is a small, hand-authored smoke benchmark for checking the evaluation pipeline across mathematics, physics, and general capabilities.

- File: `core_v1.jsonl`
- Cases: 18 total (6 per domain)
- Split: held-out evaluation only; do not include these records in training data.
- Fields: `id`, `domain`, `prompt`, `response`, `split`, `benchmark_version`.
- The `response` field is a short reference answer intended for normalized exact-match smoke scoring.

## Run

First generate a predictions JSONL file that preserves each record and adds a non-empty `prediction` field, then run:

```bash
asas-eval --input data/benchmarks/predictions_core_v1.jsonl --output reports/core_v1.json
```

The evaluator reports overall and per-domain normalized exact match. This metric is intentionally strict: semantically correct alternative wording may score zero. It is not a complete measure of reasoning, derivation quality, scientific validity, robustness, or safety.

## Limitations

This is a pipeline smoke benchmark, not a statistically representative or contamination-resistant evaluation suite. The questions are basic and the set is small. Before using scores for model claims, expand it with expert-reviewed items, difficulty tiers, multiple valid answers, step-by-step rubrics, unit/tolerance-aware numeric scoring, adversarial checks, and a separately controlled test set. Record model revision, prompt template, decoding settings, runtime, and evaluation code version for every run.
