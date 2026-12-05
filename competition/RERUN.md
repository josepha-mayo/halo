# Reproduce the opt-hf preparation result

The reference row is `qwen3-4b-data-processing-cpu16`. It measures preparation on 16 pinned CPUs on a single NVIDIA RTX PRO 6000 host. The stock image is `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The reference driver downloads public assets at their recorded revisions.

| Revision | Commit |
| --- | --- |
| Stock Halo | `f954f04cc568610049f7ce008da531ad5d620661` |
| Measured implementation | `832a6a8767be959673e5c370e3b8eecfa915a719` |

## Repeat the timed A/B

Clone the public branch and check out the exact measured implementation. Run from its clean checkout with the stock image, an idle host and writable scratch space outside the checkout. The branch contains the stock commit in its history.

```bash
git clone --single-branch --branch opt-hf-exact-prefix https://github.com/josepha-mayo/halo.git halo-entry
cd halo-entry
git checkout --detach 832a6a8767be959673e5c370e3b8eecfa915a719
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

The recorded comparison measured **26.795 s** stock and **0.772 s** optimized in the scored clock, or **34.709×**. The launch-to-exit medians were **41.0 s** and **15.1 s**. The [reference result](evidence/windowed/result.json) and [per-repeat summary](evidence/windowed/verified-summary.json) contain the checks and timings.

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

- [Halo reference benchmark guide](../agent-docs/optimization/reference-benchmarks.md)
- [Timed Hugging Face job](https://huggingface.co/jobs/josephmayo/6b1478c7dccc34da9454e5d2)
