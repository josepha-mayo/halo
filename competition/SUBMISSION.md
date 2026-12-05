# Pipelined Arrow preparation for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo
- Submission branch [`opt-hf-exact-prefix`](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix)

## What changed

For eligible flat Snappy text columns, Arrow decodes bounded Parquet page ranges in parallel. A separate producer stages the decoded groups in source order during tokenizer startup. Each packing worker receives a group when it forks, and the coordinator assigns later groups as workers finish. Halo initializes the native Qwen3 tokenizer and the Hugging Face fallback in parallel. The workers reuse the native vocabulary cache, route text outside the audited Unicode range to the Hugging Face tokenizer, and write the packed Arrow shards directly. The reader emits packing-sized batches. For long native documents, the encoder skips the tail once an exact prefix fills the sequence.

## Result

The 100,000-document preparation benchmark rose from 3,717.9 to 93,808.6 rows/s. Median scored time fell from 26.897 to 1.066 seconds, a 25.232× speedup. Three timed launches per side ran with 16 pinned CPUs on an RTX PRO 6000 host. All six produced the same ordered packed SHA-256 `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`. Median launch-to-exit time fell from 41.3 to 15.4 seconds.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

[Stock-image rerun steps](RERUN.md) · [Reference result](evidence/parallel-parquet-pages/result.json)

The fast path applies to the audited Qwen3 tokenizer and local Parquet inputs with the measured packing format.

## Builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), included in the stock image. [Unicode character ages](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) determine the range eligible for native encoding.

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
