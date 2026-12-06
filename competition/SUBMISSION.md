# Native Nemotron tokenization

Team lead: @josepha-mayo

- Track `opt-nemotron`
- Category `tokenization`
- Reference row `nemotron-3.5-lightning-tokenization-cpu16`
- Candidate branch `opt-nemotron-stream`

This candidate decodes and tokenizes each independent Parquet window in the same worker. Exact CPU output is checked before running the stock Halo reference benchmark.
