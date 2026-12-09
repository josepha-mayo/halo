# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Model: [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
- Submission branch [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text)

The stock Halo benchmark measured **62.085×** on RTX PRO 6000. Median tokenization took **0.351 s** against **21.797 s** stock. Both output digests matched on all eight launches over the same 100,000 documents.

Halo stores exact short pretoken keys and up to two token IDs in a 16-byte entry. Longer keys use the ordinary inline lookup. The pipeline computes the full-file Parquet fingerprint while initializing the tokenizer and processing frames.

[Stock Halo rerun and exact digests](RERUN.md) · [Official result](evidence/nemotron-fingerprint-overlap/reference/result.json)

The judges can rerun the stock `compare.py measure nemotron-3.5-lightning-tokenization-cpu16` command on the pinned image and baseline in [RERUN.md](RERUN.md). This is CPU tokenization on one fixed sample, not a training-step speedup. The extension builds on Gigatoken 0.9.0 (MIT); upstream notices are retained. [Public writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/nemotron-62.md).

## Final selection

@josepha-mayo selected this version for final review on 2026-12-09.
