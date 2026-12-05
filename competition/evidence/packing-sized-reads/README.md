# Packing-sized Parquet reads and exact token prefixes

On the official 100,000-document Qwen3 preparation row, median scored
time fell from **26.601 s** to **1.171 s** on an RTX PRO 6000
host with 16 pinned CPUs. The same-job speedup over stock Halo was **22.716×**.
The optimized timed repeats were 1.168 s, 1.214 s, 1.171 s.

All six timed launches published 22,199 packed rows with 90,590,358 input
tokens and the same ordered packed SHA-256.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The Parquet reader emits packing-sized batches, allowing the first groups to
reach workers sooner. For long native documents, the encoder stops at an
ASCII word boundary only after its token prefix fills the entire sequence.
It encodes the whole document when a prefix is too short.

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b143b0a5f905d98005bd800) measured `a3914b44a5c78b050d144d516315d86a3cb652c1` against
stock `f954f04cc568610049f7ce008da531ad5d620661`. The [stock Halo command](../../RERUN.md) uses
the unchanged reference kit. `previews.json` records the paired comparison
against public runtime `5a5c6cba` on the same benchmark host.
