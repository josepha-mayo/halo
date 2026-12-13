# Reproduce Gemma 4 tokenization

Run in a fresh stock Halo container using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one RTX PRO 6000 host with 16 available logical CPUs. The full benchmark uses public assets and the unmodified reference driver. Allow about 6.6 minutes for the comparison. The measured checkout contains the exact implementation. Later documentation commits leave the runtime unchanged.

```bash
set -euo pipefail
scratch=$(mktemp -d)
git clone --single-branch --branch opt-gemma-native https://github.com/josepha-mayo/halo.git "$scratch/halo"
cd "$scratch/halo"
base=70cd62be9e925056afac9b8fa005bb72573079f8
git checkout --detach f05b3e44bc21094b9185ef209278833e56aa7772
git diff --exit-code "$base" -- scripts/benchmarks/reference tests/common
export PYTHONPATH="$PWD" HF_HOME="$scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base "$base" --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

## Expected output

The input and output both contain 100,000 documents. All 103,527,061 token IDs enter the content digest.

| SHA-256 | Expected value |
|---|---|
| Input Parquet | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |
| Ordered batches | `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186` |
| Token content | `dae5e4493a27859e2b32382bb5dc99205eb24b3ef391b0a552054c3283387cab` |

[Eight launches](evidence/gemma-56-444/launches.json) · [Reference report](evidence/gemma-56-444/official-report.txt) · [Machine-readable result](evidence/gemma-56-444/result.json)
