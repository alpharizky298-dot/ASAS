# Dataset directory

Place approved JSONL datasets here. Do not commit large datasets, private data, credentials, or material whose license does not permit redistribution.

Each record must contain non-empty string fields `prompt` and `response`. Recommended metadata fields: `source`, `source_url`, `license`, `collected_at`, and `notes`.

Validate with `asas-data validate path/to/file.jsonl`.
