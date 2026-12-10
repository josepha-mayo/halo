# Packed data preparation for Qwen3

Team lead: @josepha-mayo

Supporting Halo opt-hf result for packed data preparation. The official 100,000-document row measured **50.992×** on an RTX PRO 6000 host, with scored medians of **26.720 s** stock and **0.524 s** optimized. Both revisions matched the ordered and content hashes across every launch.

Pipeline Parquet reads, parallel tokenizer initialization, exact native BPE, and stable best-fit-decreasing packing.

[Stock Halo rerun and exact digests](RERUN.md) · [Official result](evidence/verified-data-processing/result.json) · [Full writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation)

## Acknowledgment

- Rules read and accepted by: @josepha-mayo, 2026-12-03
