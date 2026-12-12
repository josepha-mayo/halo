# Qwen3 full-document tokenization at 90.233×

Team lead: @josepha-mayo

White Circle Halo Competition · `opt-hf` · `tokenization` · `Qwen/Qwen3-4B-Instruct-2507`

The scored median for 100,000 FineWeb-Edu documents fell from **25.732 s to 0.285 s**, or **90.233×** over stock Halo. The row includes tokenizer and input loading. It produced 103,997,880 token IDs in source order on an RTX PRO 6000 Blackwell host using 16 pinned CPUs. It measures CPU tokenization before packing or training.

## Where the time went

The previous version passed decoded text between processes and materialized temporary Arrow shards. The new path avoids those handoffs. Workers stream Snappy into bounded windows and encode each complete document before reusing the buffer. Each worker retains decompression history and any incomplete row. A failed validation discards provisional output for that page and falls back to Arrow. Dictionary pages use the direct path only when all indices are present in identity order. Native Qwen3 BPE preserves added tokens, the stock split rules and Unicode normalization. The loader checks every 1 MiB block of the pinned tokenizer against its ordered SHA-256 manifest in parallel. Results are assembled in source order.

The reference driver discarded one warm-up per side and interleaved three cold launches each. The measured rates were 4,041,511.5 and 364,678,110.8 text tokens per second. Whole-process medians fell from 40.8 s to 14.7 s. Inputs, batch digests, cold launches and whole launch passed.

| Revision | Three scored tokenization times |
| --- | --- |
| Stock Halo | 25.732 s, 25.994 s, 25.659 s |
| Optimized | 0.285 s, 0.281 s, 0.289 s |

All eight launches matched both digests. A separate two-pair comparison against the preceding optimized revision on the same host averaged 431.395 ms versus 286.297 ms, a **1.507×** improvement. This comparison uses a different baseline from the official score.

[Public implementation](https://github.com/josepha-mayo/halo/tree/e8e713e2b211e265689aa76ab49e3180934ff0a9) · [Official report](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-90/official-report.txt) · [Per-launch verification](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-90/verification.json) · [Result JSON](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-90/result.json)

## Rerun with stock Halo

Use a clean checkout including the stock commit on a host with 16 CPUs in the public image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The measured implementation is `e8e713e2b211e265689aa76ab49e3180934ff0a9`. Run the following inside the image from a writable directory.

```bash
set -euo pipefail
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach e8e713e2b211e265689aa76ab49e3180934ff0a9
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d)
export HF_HOME="$scratch/hf"
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base f954f04cc568610049f7ce008da531ad5d620661 --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

The expected output is 103,997,880 IDs from 100,000 input and output documents. The digests below are for the official tokenization row.

* Input Parquet SHA-256 `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`
* Ordered batch SHA-256 `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446`
* Content SHA-256 `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62`

## Models, data and reused work

- [Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- [HuggingFaceFW/fineweb-edu `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
- [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) and the [stock Halo reference driver](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/scripts/benchmarks/reference)
- [Unicode character-age data](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) and [normalization properties](https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt) for the guarded NFC path.

- [Rust Snappy](https://github.com/BurntSushi/rust-snappy) provides the stream length check. The repository retains [AMD AOCL-Compression](https://github.com/amd/aocl-compression/tree/675d5807ee07ef916eded5f088d6bcc82ba23198) for other decoding paths.

## Platforms used

Hugging Face Hub supplied the pinned tokenizer and data. [Hugging Face Jobs](https://huggingface.co/jobs/josephmayo/6b1d40d183f78225c4a12ef1) ran the official comparator in the stock Halo image. The job took 346 seconds including setup and the preliminary comparison. GitHub hosts the source and evidence. Codex assisted with implementation, testing and analysis.
