# Batched Nemotron tokenization for Halo

Team lead: @josepha-mayo

The official Nemotron 3.5 Lightning reference row went from **21.850 s to 15.574 s**, a **1.403×** speedup. The 100,000-document run produced **104,641,092 tokens** on the stock Halo image with 16 pinned CPUs on one RTX PRO 6000 node.

## Method

Halo calls the same Hugging Face tokenizer once per batch of raw documents. The batch writer builds typed Arrow token lists and attention masks directly. It uses the same EOS and truncation rules as the row processor and drops invalid rows in the write pass. The fast path checks the pinned Nemotron tokenizer asset before it runs.

## Output parity

Both warm-ups and all six timed repeats produced identical document boundaries and token IDs. Median launch-to-exit time was 37.0 s stock and 30.4 s optimized.

| Check | Value |
| --- | --- |
| Ordered batch SHA-256 | `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` |
| Content SHA-256 | `f6aa78075f564e8613b6ae08cf685a05d70a7bf597e2ace2ef23305636bce804` |
| Input Parquet SHA-256 | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |

[Benchmark job](https://huggingface.co/jobs/josephmayo/6b15855fdccc34da9459c786) · [Official result](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/nemotron/result.json) · [Verification data](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/nemotron/verification.json)

## Rerun on stock Halo

Run these commands inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on an RTX PRO 6000 node with 16 available CPUs. The driver stages public assets, discards one warm-up per revision and scores three interleaved repeats.

```bash
git clone --single-branch --branch opt-nemotron-batched-text https://github.com/josepha-mayo/halo.git halo-nemotron
cd halo-nemotron
git checkout --detach fda56f6a4c06b8dcadbbe9ee77d4f67e69709663
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 \
  --base 70cd62be9e925056afac9b8fa005bb72573079f8 \
  --root "$scratch/reference" --out "$scratch/ab"
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

For a single-revision check, run `python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16` from that revision's clean checkout in the same image. Compare `batch_digests_sha256` with the ordered digest above.

## Platforms used

Hugging Face Hub provided the pinned NVIDIA tokenizer and FineWeb-Edu sample. Hugging Face Jobs hosted the RTX PRO 6000 run. Codex assisted with implementation and verification. The benchmark loads tokenizer assets and performs no model training.

[Public fork](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text) · [NVIDIA tokenizer revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) · [Halo reference guide](https://github.com/whitecircle/halo/blob/competition/agent-docs/optimization/reference-benchmarks.md)
