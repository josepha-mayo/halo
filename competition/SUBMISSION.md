# Pipelined Arrow preparation for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo
- Submission branch [`opt-hf-exact-prefix`](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix)

## What changed

For eligible flat Snappy text columns, Arrow decodes bounded Parquet page ranges in parallel. During tokenizer startup, the reader flags documents that require Hugging Face tokenization and stages ordered groups in shared Arrow buffers. Packing workers start in parallel groups as their input arrives, and the coordinator assigns new batches as workers finish. Halo initializes the native Qwen3 tokenizer and the Hugging Face fallback in parallel. The workers encode and pack in source order and write the final Arrow shards directly.

## Result

The 100,000-document preparation benchmark rose from 3,714.3 to 115,473.4 rows/s. Median scored time fell from 26.923 to 0.866 seconds, a 31.089× speedup. Three timed launches per side ran with 16 pinned CPUs on an RTX PRO 6000 host. All six produced the ordered packed SHA-256 `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`. Median launch-to-exit time fell from 41.1 to 15.4 seconds.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

[Stock-image rerun steps](RERUN.md) · [Reference result](evidence/30x-preroute/result.json)

The fast path applies to the audited Qwen3 tokenizer and local Parquet inputs with the measured packing format.

## Builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), included in the stock image. [Unicode character ages](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) determine the range eligible for native encoding.

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
