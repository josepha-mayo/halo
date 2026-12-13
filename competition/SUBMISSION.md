# Exact streamed GPT-OSS data preparation

Team lead: @josepha-mayo  
White Circle Halo Competition · `opt-gpt-oss` · `data-processing` · `openai/gpt-oss-20b`  
Public fork branch: `opt-gpt-oss-data-processing` · Reference row: `gpt-oss-20b-data-processing-cpu16`

The official comparator measured **25.286× over stock Halo**: 23.137 s → 0.915 s, at 4,322.1 → 109,289.6 input rows/s. The clock covers raw input, tokenizer loading, tokenization, packing and Arrow write/read-back. We used 100,000 FineWeb-Edu documents, one discarded warm-up and three measured launches per side on 16 pinned CPUs in the stock Halo 1.3.1 image. The host GPU was an RTX PRO 6000; the benchmark itself used CPUs. The official input, ordered batch digest, cold-launch and whole-launch checks passed.

## Method

Streams pinned FineWeb-Edu Parquet pages through native GPT-OSS BPE, preserves ordered packing, and writes and reopens the same Arrow output. Inputs outside the verified fast-path constraints fall back to Halo. It reuses the public Nemotron Parquet ingestion path and keeps the ordinary Halo/PyArrow fallback. The pin, predicate and output order determine when the fast path is valid, not any training target or precomputed token IDs.

## Reproduce

```sh
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Compare stock `f46dfdbb0bd1217101ed308fd449485d0602d01e` and this branch on one host using the unchanged kit with three repeats. See [official report](evidence/gpt-oss-v22/official-report.txt) and [result JSON](evidence/gpt-oss-v22/result.json).

## Limits and acknowledgment

Only this reference dataset, tokenizer and data-preparation workload are measured; this is not training-step speed. The baseline is stock Halo, not another optimized implementation. Reuses [prior Nemotron ingestion code](https://github.com/josepha-mayo/halo/tree/a99625b58a880958546e7bdaa6f3d3b37d337160/halo/data/preprocessed). Codex assisted.

- Rules read and accepted by: @josepha-mayo, 2026-12-03
