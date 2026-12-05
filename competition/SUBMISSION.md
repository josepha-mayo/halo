# Audited Rust batch encoding for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo

## What changed

Halo routes documents compatible with the pinned Qwen3 tokenizer to Gigatoken’s Rust batch encoder.
The standard Hugging Face path handles other documents. The reference benchmark checks token IDs
and packed document boundaries against stock Halo.

## Result

Benchmark pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
