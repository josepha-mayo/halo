# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Submission branch [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text)

The stock Halo driver measured **5.179×** on RTX PRO 6000. The native byte-level encoder applies Nemotron’s explicit merge ranks and writes Arrow token lists. All 100,000 documents matched the stock ordered and content digests in every launch. The encoder builds its tables from NVIDIA’s tokenizer JSON during the timed run.

[Stock Halo rerun and digests](RERUN.md) · [Official result](evidence/native-nemotron-tokenization/reference/result.json)
