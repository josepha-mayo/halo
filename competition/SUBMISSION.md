# Gemma 4 native tokenization

Team lead: @josepha-mayo

- Track `opt-gemma`
- Category `tokenization`
- Reference row `gemma4-26b-a4b-tokenization-cpu16`
- Public fork branch `opt-gemma-native`

The official 100,000-document benchmark measured **43.622×** (28.730 s → 0.659 s) on RTX PRO 6000 with 16 pinned CPUs. The ordered and content digests matched across all eight launches.

The native SentencePiece BPE encoder batches exact cache probes and stores each key with its token IDs on one cache line. Gemma hashes the mapped Parquet file during tokenizer startup and joins that work before returning ordered Arrow rows. The scanner now finds eligible raw-space boundaries a block at a time before queuing the exact probes. Markers and other boundary cases use the original checks.

Run `python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16` from the clean checkout on the stock Halo image. [Paired rerun and exact digests](RERUN.md) · [Official result](../competition/evidence/gemma-43-622/result.json) · [Writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/gemma.md)

## Reused work and limits

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). This measures the raw-text tokenization path for one pinned Gemma tokenizer revision and one locked sample. It measures CPU work before packing or training.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
