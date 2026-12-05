# Single-pass raw-text preparation

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo

## What changed

Halo tokenizes raw documents in batches and drops rejected documents before writing
the token lists. Packing reads the resulting Arrow table directly. The benchmark
checks that token IDs and packed document boundaries match the stock implementation.

## Result

Benchmark pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
