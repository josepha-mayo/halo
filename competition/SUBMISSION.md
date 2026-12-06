# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Submission branch [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text)

The stock Halo benchmark measured **42.377×** on RTX PRO 6000, with a median of **0.514 s** versus **21.767 s** stock. All 100,000 documents matched the stock ordered and content digests across every launch.

Workers keep decoding ahead while the tokenizer initializes. Native encoding checks the first home slot before reading its neighbor and retains the stock token order, masks, EOS and truncation behavior.

[Stock Halo rerun and digests](RERUN.md) · [Official result](evidence/nemotron-overlapped-startup/reference/result.json)
