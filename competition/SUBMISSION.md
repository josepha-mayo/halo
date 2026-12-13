# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: tokenization
- Reference row: qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @josepha-mayo
- Branch of the public fork that holds the final code: opt-hf-tokenization-evidence

## What changed and why

The loader verifies the original tokenizer and a compact graph of merge parents. It constructs the rank table and short keys directly from those parents while workers read pages. Each worker streams a compressed Parquet page into bounded Snappy windows and emits token IDs as complete documents become available. The decoder reads ahead across several tags while applying copies in order. The native encoder probes multiple cache entries with AVX2, checks the full keys and computes misses with Qwen BPE. Unsupported pages fall back to Arrow. The coordinator returns the completed Arrow tables in source order.

## Result

The whole sample rose from 3,996,278.5 to 456,191,381.9 text tokens per second, **114.154× stock**. The reference row uses 100,000 FineWeb-Edu documents, 16 pinned CPUs, one discarded warm-up per side and three interleaved measurements per side. The full documents have variable lengths. No training batch or seed applies.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Use one RTX 6000 PRO host. Allow six minutes for the full comparison. [Rerun and hashes](RERUN.md) · [Official report](evidence/qwen-114/official-report.txt) · [Writeup](WRITEUP.md)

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
