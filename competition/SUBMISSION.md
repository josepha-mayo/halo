# Gemma 4 full-document tokenization

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: tokenization
- Reference row: gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @josepha-mayo
- Branch of the public fork that holds the final code: opt-gemma-native

## What changed and why

Workers parse disjoint sections of the merge list and restore source order before assigning ranks. A bit set tracks eligible pairs on short spans, so a merge updates only its neighbors. The encoder compares long keys byte for byte and releases worker buffers concurrently.

## Result

**56.444× stock**. Median throughput rose from 3,642,380.9 to 205,591,202.0 text tokens per second on the whole sample of 100,000 FineWeb-Edu documents. One RTX 6000 PRO host used 16 pinned CPUs, one discarded warm-up per side and three interleaved cold runs per side. Full document lengths vary. No training batch or seed applies.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Allow about 6.574 minutes for the paired comparison. [Stock rerun and exact hashes](RERUN.md) · [Official report](evidence/gemma-56-444/official-report.txt) · [Public writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/gemma.md)

## What it builds on

- https://pypi.org/project/gigatoken/0.9.0/

## Limits

Verified on the pinned Gemma 4 tokenizer, official 100,000-document sample and 16 CPUs on an RTX PRO 6000 host.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
