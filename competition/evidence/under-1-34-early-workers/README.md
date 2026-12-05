# Early packing workers on the Qwen3 reference row

On the official 100,000-document data-processing row, the candidate took
**1.255 s median** versus **26.934 s stock**, a **21.461×** speedup.
Three candidate repeats on the same RTX PRO 6000 host and 16 pinned CPUs took
1.250 s, 1.255 s, 1.260 s. Every timed launch produced 22,199 packed rows and 90,590,358 tokens.
The ordered packed SHA-256 matched across both revisions.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The diagnostic replay identified a serial delay before the standard process pool
forwarded its first batch. The candidate gives each packing worker a staged
group when the process forks and dispatches more work as workers finish.
Bounded Parquet read-ahead covers tokenizer and worker startup.

The stock benchmark driver and row are unchanged. Follow the invocation in the
[stock Halo rerun steps](../../RERUN.md) from a clean checkout of
`5a5c6cba6f75c6df5233c3ff1287f7cbfdbc7908`. The [same-job A/B](https://huggingface.co/jobs/josephmayo/6b143766dccc34da9453f675) ran stock
`f954f04cc568610049f7ce008da531ad5d620661`. The [incumbent diagnostic](https://huggingface.co/jobs/josephmayo/6b1435bb5f905d98005bb1fb)
used instrumentation and its time does not enter the score.
