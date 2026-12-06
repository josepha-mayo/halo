# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Candidate branch `opt-nemotron-startup`

The candidate keeps workers decoding independent frames during tokenizer setup and checks the cache home slot first. Official timing is pending.
