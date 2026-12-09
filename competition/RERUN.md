# Nemotron compact cache and fingerprint overlap

Team lead: @josepha-mayo

Stock Halo took **21.797 s** to tokenize the pinned 100,000 documents. The candidate took **0.351 s**, a **62.085×** speedup. Each launch produced **104,641,092 tokens** with 16 pinned CPUs on one RTX PRO 6000 node.

Halo stores short exact pretoken keys and up to two token IDs in 16-byte cache entries. Longer keys can emit directly from the existing wider cache. Halo computes the unchanged file fingerprint from the original mapped Parquet buffer while preparing the native tokenizer.

| Check | SHA-256 |
| --- | --- |
| Ordered batches | `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` |
| Token content | `f6aa78075f564e8613b6ae08cf685a05d70a7bf597e2ace2ef23305636bce804` |
| Input Parquet | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |

The two warm-ups and all six scored repeats matched both output digests. Median launch-to-exit time was 37.0 s stock and 15.0 s optimized. [Official job](https://huggingface.co/jobs/josephmayo/6b15f1565f905d9800634759) · [Stock reference output](evidence/nemotron-fingerprint-overlap/reference/official-report.txt)

## Rerun on stock Halo

Clone the public fork and use the pinned implementation commit from [`opt-nemotron-batched-text`](https://github.com/josepha-mayo/halo/tree/opt-nemotron-batched-text). Run inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one RTX PRO 6000 node with at least 16 available CPUs.

```bash
git clone --branch opt-nemotron-batched-text https://github.com/josepha-mayo/halo.git halo-nemotron
cd halo-nemotron
git checkout --detach c3b0b2afbc76ac22e3431a44debafe01076422b2
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 \
  --base 70cd62be9e925056afac9b8fa005bb72573079f8 \
  --root "$scratch/reference" --out "$scratch/ab"
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

The stock driver downloads its pinned input and tokenizer assets, discards one warm-up per revision, and scores three interleaved launches. It uses tokenizer assets only. [Reference guide](https://github.com/whitecircle/halo/blob/competition/agent-docs/optimization/reference-benchmarks.md)

## Evidence and benchmark clock

The original run recorded private implementation `fd8d5237c597e4fa5ed7b601d59ba6e72938a9df`. The public `c3b0b2afbc76ac22e3431a44debafe01076422b2` commit has matching `halo/` and `tests/` tree IDs and the same unchanged stock reference kit; only public history and submission packaging differ. The result JSON preserves the original recorded SHA.

The approximately 4m23s job duration spans setup and the full eight-launch A/B exercise, not one cold command. The 15.0s candidate launch median excludes earlier asset staging, so the exact standalone cold time is not reported in `run.minutes`. Neither wall figure is the row's tokenization clock.

The native extension builds on Marcel Rød's [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) (MIT); its license, notices, patch and source are in [the native directory](../halo/model_loading/_nemotron_native/). The rerun uses the recorded bundled extension, not a build during judging.

## Platforms used

Hugging Face Hub supplied the pinned tokenizer and FineWeb-Edu sample. Hugging Face Jobs ran the RTX benchmark. Codex assisted with implementation and verification.
