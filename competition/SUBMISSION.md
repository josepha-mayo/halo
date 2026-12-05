# Pipelined Arrow preparation for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo
- Submission branch [`opt-hf-exact-prefix`](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix)

## What changed

A separate Parquet reader starts during tokenizer initialization and streams ordered Arrow groups to packing workers.
Workers share one cold Qwen3 encoder, keep native token buffers, and use stock Hugging Face for unsupported text spans.
The publisher links the packed Arrow files into the standard dataset layout. The benchmark reads the published artifact and checks token IDs and packing boundaries against stock Halo.

## Result

The 100,000-document preparation benchmark rose from 3,757.6 to 39,169.6 rows/s. Median scored time fell from 26.613 to 2.553 seconds, a 10.424× speedup. Three timed launches per side ran with 16 pinned CPUs on an RTX 6000 PRO host. All six produced the same ordered packed SHA-256 `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`. Median launch-to-exit time fell from 40.8 to 16.9 seconds.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

[Stock-image rerun steps](RERUN.md) · [Reference result](evidence/direct-publication/result.json)

The fast path applies to the audited Qwen3 tokenizer and local Parquet inputs with the measured packing format.

## Builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), included in the stock image.

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
