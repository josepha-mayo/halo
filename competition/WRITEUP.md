# Qwen3 preparation on 16 CPUs

[Halo’s stock comparison](https://huggingface.co/jobs/josephmayo/6b14818adccc34da94551822) measured **35.194×** on `qwen3-4b-data-processing-cpu16`. The job used one RTX PRO 6000 host. Preparation ran on CPUs 0–15. No training ran. The measured code uses the original scheduler.

## Measured comparison

| Build | Scored repeat 1 | Repeat 2 | Repeat 3 | Median | Median launch to exit |
|---|---:|---:|---:|---:|---:|
| Stock | 28.398 s | 26.888 s | 26.600 s | 26.888 s | 41.0 s |
| Candidate | 0.766 s | 0.746 s | 0.764 s | 0.764 s | 15.0 s |

Throughput changed from 3,719.1 to 130,890.1 rows/s. The 45× target on this host is 0.5975 s, leaving a gap of 166.5 ms. The measured candidate was **the revised loader with direct native spans and the original scheduler** at `11947a0894436d0c44ffdc26c866e138eec36c57`.

All eight selection launches, two discarded warm-ups and six scored repeats reproduced the same ordered digest. Each used the same 100,000 FineWeb-Edu documents and produced 22,199 rows containing 90,590,358 tokens. The official input, batch digest, cold launch and whole-launch checks all passed.

- Packed SHA-256 `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`
- Full content SHA-256 `f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`

## Isolating the changes

The same machine ran the four builds in the order shown, then in reverse. Each build adds one change to the preceding one. The two measurements help screen candidates but are too few to establish a stable ranking. The fastest new two-run median was selected for the independent comparison against stock. The control repeats do not count toward the A/B.

| Build | First | Second | Median | Change vs preceding build | Startup | Streaming |
|---|---:|---:|---:|---:|---:|---:|
| Prior 34.709× build | 0.821 s | 0.815 s | 0.8180 s | — | 261.0 ms | 407.0 ms |
| Loader only | 0.850 s | 0.757 s | 0.8035 s | -14.5 ms | 234.5 ms | 419.0 ms |
| Add native spans | 0.808 s | 0.765 s | 0.7865 s | -17.0 ms | 237.5 ms | 393.0 ms |
| Add worker scheduling | 0.804 s | 0.784 s | 0.7940 s | +7.5 ms | 235.5 ms | 407.0 ms |

1. The control uses the measured 0.772 s revision from the prior build.
2. The loader divides vocabulary conversion between the parent and forked workers. They inherit the tokenizer source and write ordered shards, avoiding pickling the vocabulary into and out of a process pool.
3. The native path selects byte offsets instead of copying an entire filtered Arrow column. It continues short prefixes at a safe pretoken boundary. The separating space remains on the right, and the audited native path excludes normalization-sensitive text and added-token markers.
4. Packing workers launch in a balanced process tree. The coordinator drains each set of completed pipes, while output paths retain input order.

### Revisions

- Prior 34.709× build · `832a6a8767be959673e5c370e3b8eecfa915a719`
- Loader only · `938af66f726cdf8e7cc79052e604f033ee670a4d`
- Add native spans · `11947a0894436d0c44ffdc26c866e138eec36c57`
- Add worker scheduling · `97b48db7d9dd73a603e5722d75b9b4f1a0278e39`

## Time breakdown for the scored candidate

- Tokenizer load to worker dispatch took 234 ms, including concurrent Parquet preparation.
- Streaming took 381 ms. Worker dispatch through completion took 365 ms of that interval, and table assembly took 16 ms.
- Publishing Arrow files took 6 ms. The remaining metadata and cleanup through the final preparation log took 53 ms.

A median of 88 ms fell outside the interval from the first tokenizer log through the final preparation log. The intervals come from candidate launch logs. Their separate medians may not add up to the scored total. With all other intervals fixed, reaching 45× through worker time alone would require a further 45.6% reduction in dispatch through completion.

## What improved

On the RTX host, changing only the loader moved the startup interval by -26.5 ms and the whole preview by -14.5 ms. Adding native spans changed streaming by -26.0 ms. The new worker tree changed streaming by +14.0 ms relative to the native build. Positive values mean more time. These are observed differences across two runs per build.

An independent 4-CPU local test alternated the original and revised loader, with four fresh constructions of each. It measured the interval before the native constructor and the call itself, without reading Parquet or running any packing workers. Both produced exactly the same rank file with SHA-256 `b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186`.

| Median time on the local CPU | Original | Revised |
|---|---:|---:|
| Vocabulary conversion | 0.392 s | 0.265 s |
| Native constructor | 0.319 s | 0.253 s |
| Entire loader | 0.711 s | 0.516 s |

The scored candidate used a median of 7.155 CPU-seconds. Dividing by median wall time implies about 9.4 busy cores out of 16. At unchanged CPU work, 45× would require an average of 12.0 busy cores, including startup and readback. This is a scheduling estimate, and the amount of CPU work can also change.

## CPU checks and cost

All three new builds passed local 100,000-document content checks. The combined branch passed 51 CPU tests, including failure propagation and ordered dispatch for uneven worker groups. A separate comparison with the stock Hugging Face tokenizer matched all 280 long-document cases. The single job ran for 421.6 seconds. The estimated cost is $0.37, rounding to whole minutes at [HF's listed rate](https://huggingface.co/docs/hub/jobs-pricing).

The measured revision passed 43 CPU tests. An independent comparison with the original tokenizer matched all 151,643 vocabulary entries, 151,387 merges and 13,807 edge documents. Two further mixed-language tests reused three and six shared buffers, respectively. Each matched the stock packed IDs and lengths on 9,925 accepted documents.

## Repeat on stock Halo

From a clean directory in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on a host with at least 16 available CPUs, run the commands below.

```bash
git clone --single-branch --branch opt-hf-exact-prefix https://github.com/josepha-mayo/halo.git halo-entry
cd halo-entry
git checkout --detach 11947a0894436d0c44ffdc26c866e138eec36c57
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base f954f04cc568610049f7ce008da531ad5d620661 --root "$scratch/ref" --out "$scratch/ab"
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```
