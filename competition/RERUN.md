# Reproduce Qwen3 tokenization

Run in a fresh stock Halo container using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one RTX PRO 6000 host with 16 available logical CPUs. The full benchmark uses public assets and the unmodified reference driver. Allow about 6.0 minutes for the comparison. The measured checkout contains the exact implementation. Later documentation commits leave the runtime unchanged.

```bash
set -euo pipefail
scratch=$(mktemp -d)
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git "$scratch/halo"
cd "$scratch/halo"
base=f954f04cc568610049f7ce008da531ad5d620661
git checkout --detach f7e61cd22e67d44642b1effccccdb22fbe953ad5
git diff --exit-code "$base" -- scripts/benchmarks/reference tests/common
export PYTHONPATH="$PWD" HF_HOME="$scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base "$base" --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

## Expected output

The input and output both contain 100,000 documents. All 103,997,880 token IDs enter the content digest.

| SHA-256 | Expected value |
|---|---|
| Input Parquet | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |
| Ordered batches | `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446` |
| Token content | `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62` |

[Eight launches](evidence/qwen-114/launches.json) · [Reference report](evidence/qwen-114/official-report.txt) · [Machine-readable result](evidence/qwen-114/result.json)
