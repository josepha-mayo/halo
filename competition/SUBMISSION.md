# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Candidate branch `opt-nemotron-stream`

The stock Halo benchmark measured **30.616×** on RTX PRO 6000, with a median of **0.728 s** versus **22.291 s** stock. All 100,000 documents matched the stock ordered and content digests across every launch.

Each worker decodes and tokenizes its own Parquet page ranges. The tokenizer loads concurrently with the first reads, and the native Unicode scanner uses stock character classes with a regex fallback.

[Stock Halo rerun and digests](RERUN.md) · [Official result](evidence/nemotron-stream-tokenization/reference/result.json)
