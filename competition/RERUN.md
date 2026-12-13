# Reproduce full-document Qwen3 tokenization

Use a clean checkout with the measured commit and upstream baseline in the stock image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on an RTX PRO 6000 host. From the repository root run the following in a fresh disposable checkout.

```bash
set -euo pipefail
base=f954f04cc568610049f7ce008da531ad5d620661
head=f7e61cd22e67d44642b1effccccdb22fbe953ad5
scratch=$(mktemp -d)
git checkout -q --detach "$head"
git diff --exit-code "$base" -- scripts/benchmarks/reference tests/common
export PYTHONPATH="$PWD" HF_HOME="$scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 \
    --base "$base" --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

The exact expected output is 103,997,880 IDs from 100,000 input and output documents. The digests below are for the official tokenization row.

* Input Parquet SHA-256 `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`
* Ordered batch SHA-256 `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446`
* Content SHA-256 `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62`
