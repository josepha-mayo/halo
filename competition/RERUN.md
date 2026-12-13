# Reproduce Nemotron 3.5 Lightning tokenization

Run in a fresh stock Halo container using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one RTX PRO 6000 host with 16 available logical CPUs. The full benchmark uses public assets and the unmodified reference driver. Allow about 5.6 minutes for the comparison. The measured checkout contains the exact implementation. Later documentation commits leave the runtime unchanged.

```bash
set -euo pipefail
scratch=$(mktemp -d)
git clone --single-branch --branch opt-nemotron-batched-text https://github.com/josepha-mayo/halo.git "$scratch/halo"
cd "$scratch/halo"
base=70cd62be9e925056afac9b8fa005bb72573079f8
git checkout --detach e7f017c38069fded845a2ac86d3aab0fbd1e93ad
git diff --exit-code "$base" -- scripts/benchmarks/reference tests/common
export PYTHONPATH="$PWD" HF_HOME="$scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base "$base" --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

## Expected output

The input and output both contain 100,000 documents. All 104,641,092 token IDs enter the content digest.

| SHA-256 | Expected value |
|---|---|
| Input Parquet | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |
| Ordered batches | `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` |
| Token content | `f6aa78075f564e8613b6ae08cf685a05d70a7bf597e2ace2ef23305636bce804` |

[Eight launches](evidence/nemotron-62-819/launches.json) · [Reference report](evidence/nemotron-62-819/official-report.txt) · [Machine-readable result](evidence/nemotron-62-819/result.json)
