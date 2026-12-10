# Qwen3 full-document tokenization

Team lead: @josepha-mayo

- Track `opt-hf`
- Category `tokenization`
- Reference row `qwen3-4b-tokenization-cpu16`
- Public fork branch `opt-hf-tokenization-evidence`

The official 100,000-document benchmark measured **57.128×** (25.822 s → 0.452 s) on RTX PRO 6000 with 16 pinned CPUs. The ordered and content digests matched across all eight launches.

The loader decodes ordinary Parquet pages into bounded shared memory while the tokenizer initializes. Workers encode borrowed document spans and emit complete token lists in the original row order. The implementation uses the pinned BPE ranks, literal added-token handling, stock splitting rules and Unicode normalization.

Run `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16` from the clean checkout on the stock Halo image. [Paired rerun and exact digests](RERUN.md) · [Official result](../competition/evidence/qwen-57/result.json) · [Writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/qwen-57.md)

## Reused work and limits

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). This measures full-document tokenization, including tokenizer and input loading, on one locked sample. It measures CPU work before packing or training.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
