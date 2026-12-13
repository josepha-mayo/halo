# Qwen3 full-document tokenization

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: tokenization
- Reference row: qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @josepha-mayo
- Branch of the public fork that holds the final code: opt-hf-tokenization-evidence

## What changed and why

The loader verifies the tokenizer and its merge graph, then builds rank tables while workers read Parquet pages. Each worker streams Snappy into a bounded window and tokenizes completed documents. The AVX2 lookup verifies full keys, and the coordinator restores source order before returning Arrow arrays.

## Result

**114.154× stock**. Median throughput rose from 3,996,278.5 to 456,191,381.9 text tokens per second on the whole sample of 100,000 FineWeb-Edu documents. One RTX 6000 PRO host used 16 pinned CPUs, one discarded warm-up per side and three interleaved cold runs per side. Full document lengths vary. No training batch or seed applies.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Allow about 6.0 minutes for the paired comparison. [Stock rerun and exact hashes](RERUN.md) · [Official report](evidence/qwen-114/official-report.txt) · [Public writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/qwen-114.md)

## What it builds on

- https://github.com/marcelroed/gigatoken
- https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt
- https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt
- https://github.com/amd/aocl-compression/tree/675d5807ee07ef916eded5f088d6bcc82ba23198
- https://github.com/BurntSushi/rust-snappy

## Limits

This CPU benchmark includes loading and full-document tokenization. It excludes packing, training and GPU kernels. The fast path depends on the pinned Qwen3 tokenizer assets. Other corpora may have different hit rates.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
