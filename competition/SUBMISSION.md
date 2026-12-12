# Qwen3 full-document tokenization at 90.233×

Team lead: @josepha-mayo

White Circle Halo Competition · `opt-hf` · `tokenization` · `Qwen/Qwen3-4B-Instruct-2507`

Public fork branch `opt-hf-tokenization-evidence` · Reference row `qwen3-4b-tokenization-cpu16`

The scored median for 100,000 FineWeb-Edu documents fell from **25.732 s to 0.285 s**, or **90.233×** over stock Halo. The row includes tokenizer and input loading. It produced 103,997,880 token IDs in source order on an RTX PRO 6000 Blackwell host using 16 pinned CPUs. It measures CPU tokenization before packing or training.

Workers stream Snappy into bounded windows and encode each complete document before reusing the buffer. Each worker retains decompression history and any incomplete row. A failed validation discards provisional output for that page and falls back to Arrow. Dictionary pages use the direct path only when all indices are present in identity order. Native Qwen3 BPE preserves added tokens, the stock split rules and Unicode normalization. The loader checks every 1 MiB block of the pinned tokenizer against its ordered SHA-256 manifest in parallel. Results are assembled in source order.

The stock Halo comparator verified inputs, batch digests, cold launches and whole launch after one warm-up and three interleaved measurements per side. Run `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16` from the checkout in the stock image.

[Stock rerun and exact digests](RERUN.md) · [Official report](evidence/qwen-90/official-report.txt) · [Writeup](WRITEUP.md)

The native encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). See the writeup for dependencies, model and dataset revisions.

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
