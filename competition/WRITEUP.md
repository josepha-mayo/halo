# Full-document tokenization for Qwen3

Team lead: @josepha-mayo

Final Halo opt-hf tokenization submission. The official 100,000-document row measured **58.387×** on an RTX PRO 6000 host, with scored medians of **25.637 s** stock and **0.439 s** optimized. Both revisions matched the ordered and content hashes across every launch.

Native workers encode complete documents and process guarded fragments with the stock split and Unicode 9 NFC where required.

[Stock Halo rerun and exact digests](RERUN.md) · [Official result](evidence/qwen-58/result.json) · [Full writeup](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/qwen-58.md)
