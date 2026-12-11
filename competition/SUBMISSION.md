# Gemma 4 native tokenization

Team lead: @josepha-mayo

- Track `opt-gemma`
- Category `tokenization`
- Reference row `gemma4-26b-a4b-tokenization-cpu16`
- Public fork branch `opt-gemma-native`

The official 100,000-document benchmark measured **56.444×** (28.423 s → 0.504 s) on RTX PRO 6000 with 16 pinned CPUs. The ordered and content digests matched across all eight launches.

Halo derives Unicode symbols and safe split points from the pinned tokenizer during each run. Workers parse separate sections of the merge list, then reassemble the edges in source order. For short spans, a bit set tracks eligible pairs. Each merge updates only its two neighbors. The original ranked map handles larger spans. Short keys move to a second cache only on displacement. Workers compare long keys byte for byte and release their buffers concurrently before the pool returns.

Run `python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16` from the clean checkout on the stock Halo image. [Paired rerun and exact digests](RERUN.md) · [Official result](../competition/evidence/gemma-56-444/result.json) · [Writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/gemma.md)

## Reused work and limits

Model `google/gemma-4-26B-A4B-it`

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). This measures the raw-text tokenization path for one pinned Gemma tokenizer revision and one locked sample. It measures CPU work before packing or training.

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
