# Nemotron 3.5 Lightning tokenization at 62.819× stock Halo

Team lead: @josepha-mayo

[Submission](https://github.com/josepha-mayo/halo/blob/opt-nemotron-batched-text/competition/submission.yaml) · [Stock rerun](https://github.com/josepha-mayo/halo/blob/opt-nemotron-batched-text/competition/RERUN.md) · [Eight launch records](https://github.com/josepha-mayo/halo/blob/opt-nemotron-batched-text/competition/evidence/nemotron-62-819/launches.json) · [Official report](https://github.com/josepha-mayo/halo/blob/opt-nemotron-batched-text/competition/evidence/nemotron-62-819/official-report.txt)

Loading and tokenizing 100,000 FineWeb-Edu documents took **345.886 ms**, down from **21.728113 seconds** in stock Halo. The output contains 104,641,092 IDs. All eight official launches matched both SHA-256 digests. This is the `opt-nemotron` entry for `nemotron-3.5-lightning-tokenization-cpu16`.

## What changed

The native encoder builds its tables from spelling offsets and ranked merge triples derived from the pinned tokenizer. It verifies the original tokenizer and the index before use. Workers decode independent Parquet frames, cache exact short keys in 16-byte entries, and return IDs in source order. Input fingerprinting overlaps initialization and encoding.

Parsing a 17 MB tokenizer JSON file on every launch delayed the first worker. The 4,281,892-byte index records 131,072 vocabulary offsets and 269,443 merge triples. It derives exclusively from the tokenizer. The original public tokenizer is still required at runtime. Its chunk hashes and the index digest protect against a mismatched asset. The [index generator](https://github.com/josepha-mayo/halo/blob/opt-nemotron-batched-text/competition/build_nemotron_index.py) reconstructs the file from the pinned JSON without consulting any benchmark documents.

## Measurements

The official comparison used 16 pinned logical CPUs on one RTX PRO 6000 host, with a discarded warm-up on each side and three interleaved cold runs per side. Durations below use unrounded token throughput.

| Version | First, ms | Second, ms | Third, ms | Median tokens/s |
|---|---:|---:|---:|---:|
| Stock | 22,295.253 | 21,728.113 | 21,698.364 | 4,815,931.1 |
| Candidate | 349.552 | 345.410 | 345.886 | 302,530,155.2 |

The median from process launch to exit was 37.0 seconds for stock and 15.1 seconds for the candidate. The reported 62.819× measures the reference tokenization clock, which includes input and tokenizer loading. It excludes packing and training. Performance can change with text distribution and hardware.

## Platforms used

Hugging Face Hub provided the [pinned tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) and [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). The [Hugging Face Job](https://huggingface.co/jobs/josephmayo/6b1d5cdecc12545d6565b47d) took 336 seconds including provisioning and preliminary comparisons. The benchmark runs on CPU. The extension builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). Codex assisted with implementation and verification.

## Stock rerun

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
