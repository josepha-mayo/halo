# Exact Parquet packing with early tokenizer routing

The official 100,000-document Qwen3 preparation benchmark measured
**0.772 s median** versus **26.795 s** stock on the same RTX PRO
6000 host and 16 pinned CPUs. The reference driver reported **34.709×**.

The six timed launches had identical packed tokens and boundaries across 22,199
packed rows and 90,590,358 tokens.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The reader computes tokenizer fallback decisions while the native tokenizer starts. Small packing families start as their input becomes available and share their input through bounded Arrow buffers. The previews compare concurrent routing and shared-buffer filling (pooled), adding deeper buffering and rank-based tokenizer startup (deep), and dispatching larger batches first within a window while retaining the original shard order (scheduled).

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b1478c7dccc34da9454e5d2) measured `832a6a8767be959673e5c370e3b8eecfa915a719`
against stock `f954f04cc568610049f7ce008da531ad5d620661`. The same reference row and stock image are in the [rerun instructions](../../RERUN.md). `previews.json` records
the same-host preview measurements that preceded the full comparison.
