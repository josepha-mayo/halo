# Nemotron 3.5 Lightning full-document tokenization

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: tokenization
- Reference row: nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: none
- Team lead: @josepha-mayo
- Branch of the public fork that holds the final code: opt-nemotron-batched-text

## What changed and why

The native encoder builds its tables from spelling offsets and ranked merge triples derived from the pinned tokenizer. It verifies the original tokenizer and the index before use. Workers decode independent Parquet frames, cache exact short keys in 16-byte entries, and return IDs in source order. Input fingerprinting overlaps initialization and encoding.

## Result

**62.819× stock**. Median throughput rose from 4,815,931.1 to 302,530,155.2 text tokens per second on the whole sample of 100,000 FineWeb-Edu documents. One RTX 6000 PRO host used 16 pinned CPUs, one discarded warm-up per side and three interleaved cold runs per side. Full document lengths vary. No training batch or seed applies.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Allow about 5.602 minutes for the paired comparison. [Stock rerun and exact hashes](RERUN.md) · [Official report](evidence/nemotron-62-819/official-report.txt) · [Public writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/nemotron-62-819.md)

## What it builds on

- https://pypi.org/project/gigatoken/0.9.0/

## Limits

Measured on one pinned tokenizer and the FineWeb-Edu sample. CPU tokenization excludes packing and training. The index adds 4,281,892 bytes to the checkout.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
