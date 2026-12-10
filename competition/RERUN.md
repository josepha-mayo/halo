# Qwen3 full-document tokenization on Halo

The stock median was **25.822 s** and the optimized median was **0.452 s**, or **57.128×**. All eight launches matched **100,000 rows** and **103,997,880 token IDs**. The CPU-only job used an RTX PRO 6000 Blackwell host with 16 CPUs pinned, one discarded warm-up per arm and three interleaved measured launches per arm. Tokenization time includes loading the tokenizer and input.

| Revision | Scored tokenization times |
| --- | --- |
| Stock Halo | 25.801 s, 25.962 s, 25.822 s |
| Optimized | 0.452 s, 0.443 s, 0.478 s |

- Input Parquet SHA-256 `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`
- Ordered batch SHA-256 `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446`
- Full token content SHA-256 `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62`

[Official report](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/qwen-57/official-report.txt) · [Per-launch verification](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/qwen-57/verification.json) · [Hugging Face benchmark job](https://huggingface.co/jobs/josephmayo/6b1b08cf7e960a4a63344cde)

## Rerun with stock Halo

Use the public `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image with 16 available CPUs and writable scratch.

```bash
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach 5c2e55a3c8e6b2db65ff80f0c14e67addd0b8a8e
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d /tmp/halo-rerun.XXXXXXXX)
export HF_HOME="$scratch/hf"
cpus=$(python -c 'import os; ids=sorted(os.sched_getaffinity(0)); assert len(ids)>=16; print(",".join(map(str,ids[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-tokenization-cpu16 --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```
