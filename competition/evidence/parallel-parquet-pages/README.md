# Bounded parallel Parquet page decoding

On the official 100,000-document Qwen3 preparation row, median scored
time fell from **26.897 s** to **1.066 s** on an RTX PRO 6000
host with 16 pinned CPUs. The same-job speedup over stock Halo was **25.232×**.
The optimized timed repeats were 1.023 s, 1.091 s, 1.066 s.

All six timed launches published 22,199 packed rows with 90,590,358 input
tokens and the same ordered packed SHA-256.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

A bounded decoder splits a flat Snappy text column into ordered page windows.
Each window is decoded by PyArrow against the original page bytes. The producer
keeps packing order and passes unsupported layouts to its ordinary Parquet reader.

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b145a265f905d98005c23c3) measured `ecd8bc7000e9c26eee0c16792e6aa84004467ca3` against
stock `f954f04cc568610049f7ce008da531ad5d620661`. The [stock Halo command](../../RERUN.md) uses
the unchanged reference kit. `previews.json` records the paired comparison
against public runtime `a3914b44` on the same benchmark host.
