# Pipelined Arrow preparation for Qwen3

- Track opt-hf
- Model Qwen/Qwen3-4B-Instruct-2507
- Category data-processing
- Reference row qwen3-4b-data-processing-cpu16
- Team lead @josepha-mayo
- Submission branch [`opt-hf-exact-prefix`](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix)

## Method

Reader threads identify text requiring the fallback tokenizer and copy each batch into its own shared-memory slot. When the bounded queue fills, the reader waits for a free slot. Oversized batches use scratch storage. Workers receive batches in order and publish packed shards with the original boundaries. Initialization reconstructs merge pairs from the audited Qwen3 vocabulary ranks while the reader fills the queue. The loader splits the verified vocabulary across processes. Native workers read text directly by byte offset and resume short prefixes at safe word boundaries.

## Measurement

The stock Halo driver measured **35.194×** on `qwen3-4b-data-processing-cpu16` with 16 pinned CPUs on an RTX PRO 6000 host. Median scored preparation took **26.888 s** on stock and **0.764 s** on this build. Launch-to-exit medians were 41.0 s and 15.0 s. All six scored recordings agreed on the packed output from 100,000 documents.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

[Results and profiling](WRITEUP.md) · [Stock Halo rerun](RERUN.md) · [Evidence](evidence/solo/README.md)

## Builds on

[Gigatoken](https://github.com/marcelroed/gigatoken), [Unicode character ages](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) and [Unicode normalization properties](https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt).

## Acknowledgment

- Rules read and accepted by @josepha-mayo, 2026-12-03
