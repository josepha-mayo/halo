# Exact Parquet packing with parallel worker launch

The official 100,000-document Qwen3 preparation benchmark measured
**1.021 s median** versus **27.106 s** stock on the same RTX PRO
6000 host and 16 pinned CPUs. The reference driver reported **26.548×**.

The six timed launches had identical packed tokens and boundaries across 22,199
packed rows and 90,590,358 tokens.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

Packing workers start in parallel process groups and receive input through reusable Arrow buffers.

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b14614a5f905d98005c389f) measured `d2b265e538a281f7380cd487998f31bd007be362`
against stock `f954f04cc568610049f7ce008da531ad5d620661`. The unchanged reference command is
in the [stock Halo rerun instructions](../../RERUN.md). `previews.json` records
the same-host preview measurements that preceded the full comparison.
