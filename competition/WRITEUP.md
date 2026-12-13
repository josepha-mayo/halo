# Qwen3 full-document tokenization at 114.154× stock Halo

Team lead: @josepha-mayo

[Submission](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/submission.yaml) · [Stock rerun](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/RERUN.md) · [Eight launch records](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-114/launches.json) · [Official report](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-114/official-report.txt)

On the official Halo `qwen3-4b-tokenization-cpu16` row, the median time to load and tokenize 100,000 FineWeb-Edu documents fell from **26.023682 s to 227.970 ms**. The output contained 103,997,880 token IDs. The benchmark used 16 pinned logical CPUs on a single Hugging Face RTX PRO 6000 host. This result covers full-document tokenization. It excludes sequence packing, training and GPU execution.

## What changed

The input is a Parquet column compressed with Snappy. A conventional pipeline decodes strings into an intermediate table, splits them into pieces and passes the pieces through byte-pair encoding. We assign independent pages to workers. Each worker decodes into a bounded window and tokenizes completed documents as it advances. The window preserves the copy history and any incomplete row. The coordinator restores source order before returning the Arrow arrays.

Snappy tags have variable lengths. Reading one tag before finding the address of the next can leave the CPU waiting. The optimized decoder reads possible continuations ahead of time when it has sufficient input and output space. It chooses the valid continuation using the current tag and executes copies in order. A checked path handles tails and overlapping copies. A failed page validation discards provisional output and falls back to Arrow.

The native Qwen encoder batches cache probes using AVX2. It checks the actual bytes and length of a piece before reusing its token sequence. On a miss it computes the BPE result. The encoder checks the tokenizer and its merge graph before dispatch. It builds the native rank tables while workers prepare the first pages. The native path preserves the stock split pattern, added tokens and normalization. It uses no precomputed document outputs. Different corpora and CPU architectures can change these gains.

## Removing duplicate startup work

The graph contains a permutation of the 256 byte values followed by two parent IDs for each of 151,387 merges. The graph builder checks that each parent pair concatenates to the expected vocabulary entry at that rank. It uses the pinned tokenizer alone. The runtime authenticates both files, then builds the rank table and the keys for pieces up to 15 bytes long concurrently. Longer pieces use ordinary BPE. The source identity is retained only inside the process that verified it. Generic inputs use the JSON loader.

The first implementation reduced CPU use but took longer on the RTX host. Reading the graph before launching the workers and removing a second check of identical immutable bytes made the next version faster in both comparison orders.

## Measurements

The [same job](https://huggingface.co/jobs/josephmayo/6b1e977883f78225c4a297bc) measured the previous optimized build first in a separate two-pair screen. Mean elapsed time fell from 269.121 to 249.452 ms, a **1.079×** improvement. The official ratio below uses the unmodified Halo stock baseline. It includes one discarded warm-up on each side followed by three interleaved cold measurements on each side.

| Revision | Run 1, ms | Run 2, ms | Run 3, ms | Median text tokens/s |
|---|---:|---:|---:|---:|
| Stock f954f04c | 26,023.682 | 26,181.992 | 25,525.679 | 3,996,278.5 |
| Candidate f7e61cd2 | 228.071 | 226.208 | 227.970 | 456,191,381.9 |

The full process also has startup and validation costs outside the benchmark clock. The official median from launch to exit fell from 41.0 s to 14.6 s. Halo passed all four checks for inputs, cold launches, whole launches and batch digests.

## Platforms used

Hugging Face Jobs hosted the [official comparison](https://huggingface.co/jobs/josephmayo/6b1e977883f78225c4a297bc) on one RTX PRO 6000 machine. The job took 348 seconds from creation through completion, including provisioning and the two preliminary comparison pairs. The reference workload ran on 16 pinned logical CPUs. Hugging Face Hub supplied the Qwen tokenizer and FineWeb-Edu sample. No model weights were loaded.

## Reproduce

Run from the clean measured revision in the stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image. Use the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and the reference row's sample from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). The comparison requires the upstream base commit in Git history.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

The measured revision is `f7e61cd22e67d44642b1effccccdb22fbe953ad5`. The upstream base is `f954f04cc568610049f7ce008da531ad5d620661`. Run this paired comparison in a fresh container.

```bash
set -euo pipefail
scratch=$(mktemp -d)
git clone --single-branch --branch opt-hf-tokenization-evidence https://github.com/josepha-mayo/halo.git "$scratch/halo"
cd "$scratch/halo"
base=f954f04cc568610049f7ce008da531ad5d620661
git checkout --detach f7e61cd22e67d44642b1effccccdb22fbe953ad5
git diff --exit-code "$base" -- scripts/benchmarks/reference tests/common
export PYTHONPATH="$PWD" HF_HOME="$scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONDONTWRITEBYTECODE=1
cpus=$(python -c 'import os; c=sorted(os.sched_getaffinity(0)); assert len(c)>=16; print(",".join(map(str,c[:16])))')
taskset -c "$cpus" python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base "$base" --root "$scratch/reference" --out "$scratch/ab" --timeout 90
python scripts/benchmarks/reference/compare.py report "$scratch/ab"
```

| SHA-256 | Expected value |
|---|---|
| Input Parquet | `6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf` |
| Ordered batch digests | `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446` |
| Token content | `4ab6a53af7e4cafcda68bfcaedd3f137754a63b97b042a956854d660b521cc62` |

This work builds on [Gigatoken](https://github.com/marcelroed/gigatoken), [rust-snappy](https://github.com/BurntSushi/rust-snappy), [AOCL Compression](https://github.com/amd/aocl-compression/tree/675d5807ee07ef916eded5f088d6bcc82ba23198) and Unicode's [age](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) and [normalization](https://www.unicode.org/Public/17.0.0/ucd/DerivedNormalizationProps.txt) tables.
