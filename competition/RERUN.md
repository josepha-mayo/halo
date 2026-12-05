# Reproduce the opt-hf preparation result

The reference row is `qwen3-4b-data-processing-cpu16`. It measures preparation on 16 pinned CPUs on a single NVIDIA RTX PRO 6000 host. The stock image is `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The reference driver downloads public assets at their recorded revisions.

| Revision | Commit |
| --- | --- |
| Stock Halo | `f954f04cc568610049f7ce008da531ad5d620661` |
| Measured implementation | `2232ee1bc1fab44b9cc66e3bbb3ed8abdde08619` |

## Repeat the timed A/B

Clone the submission fork and check out branch `opt-hf-exact-prefix`. Run from its clean checkout with the stock image, an idle host and writable scratch space outside the checkout. The branch contains the stock commit in its history.

```bash
scratch=$(mktemp -d)
docker run --rm --gpus 1 --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$PWD:/halo-entry" -v "$scratch:/scratch" -w /halo-entry \
  -e HOME=/scratch -e PYTHONPATH=/halo-entry -e HF_HOME=/scratch/hf \
  -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 \
  scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 \
  --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root /scratch/reference --out /scratch/ab
```

The driver runs one warm-up and three timed repeats per side using the stock row settings. From the same checkout, render its report against the mounted output.

```bash
docker run --rm --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$PWD:/halo-entry" -v "$scratch:/scratch" -w /halo-entry \
  -e HOME=/scratch -e PYTHONPATH=/halo-entry \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 \
  scripts/benchmarks/reference/compare.py report /scratch/ab
```

The recorded comparison measured **26.613 s** stock and **2.553 s** optimized in the scored clock, or **10.424×**. The launch-to-exit medians were **40.8 s** and **16.9 s**. The [reference result](evidence/direct-publication/result.json) and [per-repeat summary](evidence/direct-publication/verified-summary.json) contain the checks and timings.

## Verify the packed artifact on either revision

Run this command once per revision from a clean checkout in the stock image. Give each checkout its own empty reference root and Hugging Face cache. The timed comparison above independently verifies both revisions in one job.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Each `REFERENCE_RESULT` record contains this `batch_digests_sha256`. It hashes the ordered reference batch digests for the published `input_ids` and `seq_lengths`.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

Both revisions process **100,000** input documents and publish **22,199** packed rows with **90,590,358** input tokens. The canonical sample Parquet SHA-256 is `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`.

In a separate clean check on the same image, stock took **73.871 s** and the candidate took **48.035 s** end to end, including the model download and sample build in separate empty caches. The candidate took **2.653 s** in the scored clock of that single check. [Clean check record](evidence/direct-publication/stock-image-measure.json)

- [Halo reference benchmark guide](../agent-docs/optimization/reference-benchmarks.md)
- [Timed Hugging Face job](https://huggingface.co/jobs/josephmayo/6b1411065f905d98005aeb32)
