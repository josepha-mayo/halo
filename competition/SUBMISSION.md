# Batched Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Submission branch [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text)

The stock Halo driver measured **1.403×** on RTX PRO 6000. Batching the same Hugging Face tokenizer and building the Arrow output in one pass reduced scored time from **21.850 s to 15.574 s**. All repeats matched the stock ordered and content digests.

[Stock Halo rerun and digests](RERUN.md) · [Official result](evidence/verified-nemotron-tokenization/result.json) · [Full writeup](https://josephmayo-halo-opt-hf-qwen3-preparation.static.hf.space/nemotron.html)
