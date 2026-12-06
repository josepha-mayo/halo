# Reproduce full-document tokenization on stock Halo

The official `qwen3-4b-tokenization-cpu16` row uses a pinned 100,000-document FineWeb-Edu sample and 16 CPU workers. Both revisions ran on the same NVIDIA RTX PRO 6000 Blackwell Server Edition host in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The driver downloads the model and dataset from public repositories.

## Repeat the timed A/B

Run these commands inside the stock image with 16 available CPUs and writable scratch. Start with a clean checkout. The comparator runs the stock commit and the measured commit with the same reference settings. It discards one warm-up and scores three interleaved repeats per side.

```bash
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach c05af460ea2bace73a757970846cd54131d30b88
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 \
  --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root "$scratch/reference" --out "$scratch/ab"
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

To check either revision individually, use its clean checkout and a fresh cache and reference root inside the same image.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16 --root "$scratch/reference" --out "$scratch/measure"
```

## Expected output

| Check | Expected value |
| --- | --- |
| Input documents | 100,000 |
| Output rows | 100,000 |
| Output tokens | 103,997,880 |
| Ordered batch SHA-256 | `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446` |
| Content SHA-256 | `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62` |
| Reference Parquet SHA-256 | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |

The measured medians were **25.930 s** stock and **0.514 s** optimized in the scored clock, a **50.452×** speedup. Median launch-to-exit times were **40.7 s** and **14.9 s**. All six timed launches and both warm-ups matched the ordered and content digests.

[Official result](evidence/verified-tokenization/result.json) · [Per-repeat verification](evidence/verified-tokenization/verification.json) · [Benchmark job](https://huggingface.co/jobs/josephmayo/6b14be155f905d98005dee16)
