# Isolated vocabulary loading, native encoding and worker scheduling

The official 100,000-document Qwen3 preparation benchmark measured
**0.764 s median** versus **26.888 s** stock on the same RTX PRO
6000 host and 16 pinned CPUs. The reference driver reported **35.194×**.

The six timed launches had identical packed tokens and boundaries across 22,199
packed rows and 90,590,358 tokens.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The control is the prior 0.772 s implementation. The loader build changes only vocabulary construction. The native build adds sparse Arrow spans and continuation at safe pretoken boundaries. The fork build additionally launches a balanced tree of packing workers and drains every ready pipe per poll.

The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b14818adccc34da94551822) measured `11947a0894436d0c44ffdc26c866e138eec36c57`
against stock `f954f04cc568610049f7ce008da531ad5d620661`. The same reference row and stock image are in the [rerun instructions](../../RERUN.md). `previews.json` records
the same-host preview measurements that preceded the full comparison.
