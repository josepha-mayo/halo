# Gemma 4 native tokenization

Team lead: @josepha-mayo

- Track `opt-gemma`
- Category `tokenization`
- Reference row `gemma4-26b-a4b-tokenization-cpu16`
- Public fork branch `opt-gemma-native`

The official 100,000-document benchmark measured **36.645×** (28.753 s → 0.785 s) on RTX PRO 6000 with 16 pinned CPUs. The ordered and content digests matched across all eight launches.

The loader prepares the pinned Gemma tokenizer while workers decode independent Parquet frames. The native SentencePiece BPE path caches exact pieces and writes the resulting token IDs into ordered Arrow columns, preserving the model’s normalization, added tokens and EOS.

Run `python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16` from the clean checkout on the stock Halo image. [Paired rerun and exact digests](RERUN.md) · [Official result](../competition/evidence/gemma/result.json) · [Writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/gemma.md)

## Reused work and limits

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). This measures the raw-text tokenization path for one pinned Gemma tokenizer revision and one locked sample. It measures CPU work before packing or training.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
