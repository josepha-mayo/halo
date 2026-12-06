# Full-document tokenization for Qwen3

Team lead: @josepha-mayo

Supporting Halo opt-hf measurement. The official 100,000-document row measured **50.452×** on an RTX PRO 6000 host, with scored medians of **25.930 s** stock and **0.514 s** optimized. Both revisions matched the ordered and content hashes across every launch.

Encode complete documents with native BPE, verified added-token handling, Oniguruma splitting, and Unicode 9 NFC parity.

[Stock Halo rerun and exact digests](RERUN.md) · [Official result](evidence/verified-tokenization/result.json) · [Full writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation)
