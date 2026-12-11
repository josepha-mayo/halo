# Gemma 4 native tokenization at 56.444×

Team lead: @josepha-mayo

White Circle Halo Competition · `opt-gemma` · tokenization

Halo derives Unicode symbols and safe split points from the pinned tokenizer during each run. Workers parse separate sections of the merge list, then reassemble the edges in source order. For spans of up to 32 symbols, a bit set tracks eligible pairs. Each merge updates only its two neighbors. The original ranked map handles larger spans. Short keys move to a second cache only on displacement. Workers compare long keys byte for byte and release their buffers concurrently before the pool returns.

## Results

The stock median was **28.423 s** and the optimized median was **0.504 s**, or **56.444×**. All eight launches matched **100,000 rows** and **103,527,061 token IDs**. The CPU-only job used an RTX PRO 6000 Blackwell host with 16 CPUs pinned, one discarded warm-up per arm and three interleaved measured launches per arm. Tokenization time includes loading the tokenizer and input.

| Revision | Scored tokenization times |
| --- | --- |
| Stock Halo | 28.349 s, 28.423 s, 28.430 s |
| Optimized | 0.509 s, 0.504 s, 0.503 s |

- Input Parquet SHA-256 `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`
- Ordered batch SHA-256 `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186`
- Full token content SHA-256 `dae5e4493a27859e2b32382bb5dc99205eb24b3ef391b0a552054c3283387cab`

[Official report](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/gemma-56-444/official-report.txt) · [Per-launch verification](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/gemma-56-444/verification.json) · [Hugging Face benchmark job](https://huggingface.co/jobs/josephmayo/6b1c6199cc12545d6562bed5)


This measures the raw-text tokenization path for one pinned Gemma tokenizer revision and one locked sample. It measures CPU work before packing or training.

The kit calculates the speedup from throughput before rounding wall times. [Machine-readable result](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/gemma-56-444/result.json)

## Rerun with stock Halo

Use the public `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image with 16 available CPUs and writable scratch.

```bash
git clone --single-branch --branch opt-gemma-native https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach f05b3e44bc21094b9185ef209278833e56aa7772
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d /tmp/halo-rerun.XXXXXXXX)
export HF_HOME="$scratch/hf"
cpus=$(python -c 'import os; ids=sorted(os.sched_getaffinity(0)); assert len(ids)>=16; print(",".join(map(str,ids[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run \
  gemma4-26b-a4b-tokenization-cpu16 --base 70cd62be9e925056afac9b8fa005bb72573079f8 \
  --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```


[Public fork manifest](https://github.com/josepha-mayo/halo/blob/opt-gemma-native/competition/submission.yaml)
