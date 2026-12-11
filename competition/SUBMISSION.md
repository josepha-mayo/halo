# Qwen3 full-document tokenization

Team lead: @josepha-mayo

- Track `opt-hf`
- Model `Qwen/Qwen3-4B-Instruct-2507`
- Category `tokenization`
- Reference row `qwen3-4b-tokenization-cpu16`
- Public fork branch `opt-hf-tokenization-evidence`

The official 100,000-document benchmark measured **60.648×** (25.633 s → 0.423 s) on RTX PRO 6000 with 16 pinned CPUs. The ordered and content digests matched across all eight launches.

The loader decodes ordinary Parquet pages into bounded shared memory while the tokenizer initializes. The routing pass records the first guarded byte for affected rows. Native workers split only the affected suffix into the same audited fragments, apply the stock split and Unicode 9 NFC where required, and emit complete lists in source order using the pinned BPE ranks and added tokens. The parent assembles closed Arrow shards in source order while the worker processes finish exiting. The faster Snappy decoder handles PLAIN Parquet pages on x86-64-v3 CPUs. The original Google Snappy decoder is available on other CPUs and when the fast decoder rejects a page. Workers assemble ordered Arrow rows with the audited tokenizer. The faster Snappy decoder handles PLAIN Parquet pages on x86-64-v3 CPUs. The original Google Snappy decoder is available on other CPUs and when the fast decoder rejects a page. The Arrow assembly and exact tokenization rules are unchanged.

Run `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16` from the clean checkout on the stock Halo image. [Paired rerun and exact digests](RERUN.md) · [Official result](../competition/evidence/qwen-60/result.json) · [Writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/qwen-60.md)

## Reused work and limits

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). This measures full-document tokenization, including tokenizer and input loading, on one locked sample. It measures CPU work before packing or training.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
