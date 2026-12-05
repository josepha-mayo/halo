# Streaming the Qwen3 preparation workload

The [new reference run](https://huggingface.co/jobs/josephmayo/6b1478c7dccc34da9454e5d2) measured **34.709×**. On the same RTX PRO 6000 host, stock took **26.795 s** and the candidate took **0.772 s**. The official row runs on 16 pinned CPUs. [Full-document tokenization](https://josephmayo-halo-opt-hf-qwen3-preparation.static.hf.space/#tokenization) is supplemental work on a different row.

## What changed

Each reader thread checks whether a text batch needs the Hugging Face fallback tokenizer and copies the batch into a reserved shared-memory slot. The coordinator delivers the slots in source order. A full queue pauses the reader until a worker returns a slot. A batch too large for a slot still goes to disk. On this row the queue can reserve up to 128 slots of 12 MiB each, doubling the previous maximum virtual mapping to 1.5 GiB. Physical use depends on the bytes written.

The selected build starts the reader while it reconstructs native BPE ranks from the hash-verified Qwen3 tokenizer. The benchmark, workload and output checks are unchanged. The three preview variants combine several changes, so the timings do not isolate the effect of queue depth alone.

The selected build passed 41 CPU tests. A separate stress test with three and six slots preserved all 17,067 accepted rows in source order, including an oversized batch handled through scratch storage.

## Selection

Six single-launch screens ran in forward then reverse order on the same host. All matched the public digest. The fastest two-run median selected the implementation for the independent three-per-side stock comparison.

| Variant | Screen 1 | Screen 2 | Median |
|---|---:|---:|---:|
| Concurrent routing and shared-buffer writes | 0.892 s | 0.867 s | 0.8795 s |
| Deeper queue and rank-based startup | 0.785 s | 0.783 s | 0.7840 s |
| Larger groups first within each window | 0.843 s | 0.824 s | 0.8335 s |

The selected variant was **deeper queue and rank-based startup**, revision `832a6a8767be959673e5c370e3b8eecfa915a719`. The stock comparator was `f954f04cc568610049f7ce008da531ad5d620661`. The official row was `qwen3-4b-data-processing-cpu16`.

| Official measurement | Repeat 1 | Repeat 2 | Repeat 3 | Median from launch to exit |
|---|---:|---:|---:|---:|
| Stock | 26.795 s | 26.532 s | 27.191 s | 41.0 s |
| Candidate | 0.772 s | 0.754 s | 0.822 s | 15.1 s |

The six scored launches produced the same 22,199 packed rows and 90,590,358 tokens from 100,000 documents. The official checks for inputs, batch digests, cold launches and whole launches all passed. Recomputing the ordered block SHA-256 gave `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee` in each recording. The full content SHA-256 was `f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`.

## Time breakdown

These are medians from the launch logs of independent jobs. The tokenizer and reader run concurrently. Clock boundaries measure wall time, so the tokenizer interval also covers overlapping input work. Independent medians may not sum to the total.

| Interval | Prior 31.089× build | Previous rank loader | Submitted build |
|---|---:|---:|---:|
| Tokenizer load to streaming | 0.316 s | 0.262 s | 0.256 s |
| Entire streaming interval | 0.405 s | 0.476 s | 0.367 s |
| Within streaming, worker dispatch through completion | 0.387 s | 0.459 s | 0.351 s |
| Within streaming, assembling the Arrow table | 0.018 s | 0.017 s | 0.016 s |
| Publishing Arrow files | 0.007 s | 0.006 s | 0.006 s |
| Metadata and cleanup through Done | 0.054 s | 0.038 s | 0.048 s |
| Other setup and artifact readback | 0.090 s | 0.089 s | 0.088 s |
| Scored total | 0.866 s | 0.868 s | 0.772 s |

At the stock speed on this host, 45× requires **0.5954 s**. The candidate would need to save **0.1766 s**. Keeping the measured non-streaming time constant would leave **0.1904 s** for streaming, compared with **0.367 s** measured.

The single job ran for 383.4 seconds, including screening and warm-ups. Estimated charge **$0.32**, rounding up to whole minutes at [Hugging Face Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing). No model training ran.
