# Reproduce packed data preparation on stock Halo

The official `qwen3-4b-data-processing-cpu16` row uses a pinned 100,000-document FineWeb-Edu sample and 16 CPU workers. Both revisions ran on the same NVIDIA RTX PRO 6000 Blackwell Server Edition host in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The driver downloads the model and dataset from public repositories.

## Repeat the timed A/B

Run these commands inside the stock image with 16 available CPUs and writable scratch. Start with a clean checkout. The comparator runs the stock commit and the measured commit with the same reference settings. It discards one warm-up and scores three interleaved repeats per side.

```bash
git clone --single-branch --branch opt-hf-exact-prefix https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach d6b60c3f2821f8de728f36aba12b75a46a338a15
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 \
  --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root "$scratch/reference" --out "$scratch/ab"
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

To check either revision individually, use its clean checkout and a fresh cache and reference root inside the same image.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16 --root "$scratch/reference" --out "$scratch/measure"
```

## Expected output

| Check | Expected value |
| --- | --- |
| Input documents | 100,000 |
| Output rows | 22,199 |
| Output tokens | 90,590,358 |
| Ordered batch SHA-256 | `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee` |
| Content SHA-256 | `f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211` |
| Reference Parquet SHA-256 | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |

The measured medians were **26.720 s** stock and **0.524 s** optimized in the scored clock, a **50.992×** speedup. Median launch-to-exit times were **40.8 s** and **14.8 s**. All six timed launches and both warm-ups matched the ordered and content digests.

[Official result](evidence/verified-data-processing/result.json) · [Per-repeat verification](evidence/verified-data-processing/verification.json) · [Benchmark job](https://huggingface.co/jobs/josephmayo/6b14b8f0dccc34da9456248b)
