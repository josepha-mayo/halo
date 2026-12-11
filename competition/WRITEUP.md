# Qwen3 full-document tokenization at 60.648×

Team lead: @josepha-mayo

White Circle Halo Competition · `opt-hf` · tokenization

The loader decodes ordinary Parquet pages into bounded shared memory while the tokenizer initializes. The routing pass records the first guarded byte for affected rows. Native workers split only the affected suffix into the same audited fragments, apply the stock split and Unicode 9 NFC where required, and emit complete lists in source order using the pinned BPE ranks and added tokens. The parent assembles closed Arrow shards in source order while the worker processes finish exiting. The faster Snappy decoder handles PLAIN Parquet pages on x86-64-v3 CPUs. The original Google Snappy decoder is available on other CPUs and when the fast decoder rejects a page. Workers assemble ordered Arrow rows with the audited tokenizer.

## Results

The stock median was **25.633 s** and the optimized median was **0.423 s**, or **60.648×**. All eight launches matched **100,000 rows** and **103,997,880 token IDs**. The CPU-only job used an RTX PRO 6000 Blackwell host with 16 CPUs pinned, one discarded warm-up per arm and three interleaved measured launches per arm. Tokenization time includes loading the tokenizer and input.

| Revision | Scored tokenization times |
| --- | --- |
| Stock Halo | 25.633 s, 25.870 s, 25.575 s |
| Optimized | 0.423 s, 0.423 s, 0.422 s |

- Input Parquet SHA-256 `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf`
- Ordered batch SHA-256 `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446`
- Full token content SHA-256 `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62`

[Official report](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/qwen-60/official-report.txt) · [Per-launch verification](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/main/reference/qwen-60/verification.json) · [Hugging Face benchmark job](https://huggingface.co/jobs/josephmayo/6b1c3eaf83f78225c49d8d31)


This measures full-document tokenization, including tokenizer and input loading, on one locked sample. It measures CPU work before packing or training.

## Rerun with stock Halo

Use the public `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image with 16 available CPUs and writable scratch.

```bash
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git halo-checkout
cd halo-checkout
git checkout --detach bcfc5fae6bc0eb399876b07b376289368decbb21
export PYTHONPATH="$PWD" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
scratch=$(mktemp -d /tmp/halo-rerun.XXXXXXXX)
export HF_HOME="$scratch/hf"
cpus=$(python -c 'import os; ids=sorted(os.sched_getaffinity(0)); assert len(ids)>=16; print(",".join(map(str,ids[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-tokenization-cpu16 --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```


[Public fork manifest](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/submission.yaml)

## Models, data and reused work

- [Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- [HuggingFaceFW/fineweb-edu `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
- [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) and the [stock Halo reference driver](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/scripts/benchmarks/reference)
- [Unicode character-age data](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) and [normalization properties](https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt) for the guarded NFC path.

- [AMD AOCL-Compression 6.0.1](https://github.com/amd/aocl-compression/tree/675d5807ee07ef916eded5f088d6bcc82ba23198) supplies the optional Snappy decoder. The original Google Snappy remains the fallback.

## Platforms used

Hugging Face Hub supplied the public tokenizer and dataset. Hugging Face Jobs ran the comparison in the stock Halo image. The measured A/B completed in 5 minutes 49 seconds including setup, with an estimated compute ceiling of USD 0.28. Codex assisted with implementation and verification.
