# Ordered streaming Parquet preparation for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo

## What changed

Halo reads local Parquet in order and overlaps native encoding, BFD grouping, and packed Arrow writes.
Workers share one cold Qwen3 encoder, keep native token buffers, and use stock Hugging Face for unsupported text spans.
The standard dataset writer finalizes the artifact. The benchmark checks token IDs and packing boundaries against stock Halo.

## Result

Benchmark pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
