# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Submission branch [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text)

The stock Halo benchmark measured **39.668×** on RTX PRO 6000, with a median of **0.556 s** versus **22.073 s** stock. All 100,000 documents matched the stock ordered and content digests across every launch.

The pipeline balances frames by decoded size and decodes Snappy PLAIN pages directly while the tokenizer loads. Workers copy a single prepared vocabulary cache and emit the original token IDs and masks in document order.

[Stock Halo rerun and digests](RERUN.md) · [Official result](evidence/nemotron-balanced-frames/reference/result.json)
