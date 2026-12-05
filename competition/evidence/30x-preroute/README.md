# Exact Parquet packing with early tokenizer routing

The official 100,000-document Qwen3 preparation benchmark measured
**0.866 s median** versus **26.923 s** stock on the same RTX PRO
6000 host and 16 pinned CPUs. The reference driver reported **31.089×**.

The six timed launches had identical packed tokens and boundaries across 22,199
packed rows and 90,590,358 tokens.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The reader computes tokenizer fallback decisions while the native tokenizer starts. Small packing families start as their input becomes available and share their input through bounded Arrow buffers.

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b14685cdccc34da945495a2) measured `cedea04ff65c50be418ba9fb6cce35fc2d76d9bd`
against stock `f954f04cc568610049f7ce008da531ad5d620661`. The same reference row and stock image are in the [rerun instructions](../../RERUN.md). `previews.json` records
the same-host preview measurements that preceded the full comparison.
