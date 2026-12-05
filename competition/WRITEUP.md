# Cold Qwen3 data preparation, from 27.106 s to 1.021 s

Team lead: @josepha-mayo

We sped up Halo’s raw-text preparation for Qwen3-4B-Instruct-2507. On the official 100,000-document FineWeb-Edu row, throughput rose from **3,689.2 to 97,943.2 input rows per second**. The scored median fell from **27.106 s to 1.021 s**, a **26.548×** speedup.

## Where the time went

Arrow decodes independent page ranges from eligible flat Snappy text columns in parallel. A bounded producer stages the decoded groups in source order during tokenizer startup and hands them off through reusable shared Arrow buffers. Other layouts use the ordinary Parquet reader. Small groups of packing workers fork concurrently, and the coordinator assigns more input as workers finish.

Halo verifies the local Qwen tokenizer files and initializes Rust Gigatoken and the stock Hugging Face tokenizer concurrently. Workers reuse the native vocabulary cache. The Hugging Face fallback reads the same verified tokenizer asset bytes and reuses connections between packing batches. A Unicode guard sends text with possible added-token markers or unsupported characters to the stock tokenizer. For long documents, both paths can stop at a safe word boundary after the encoded prefix fills the sequence budget. A short prefix triggers a full encode. The publisher links the already-written files into the standard Hugging Face Datasets layout, so the packed tokens only need one serialization pass on a filesystem that supports hard links.

## What matched

The stock and optimized revisions ran in the same Hugging Face job with 16 pinned CPUs on an RTX PRO 6000 host. Each side ran three timed repeats and a discarded warm-up. The optimized times were **1.004 s, 1.074 s, and 1.021 s**. Median launch-to-exit time fell from **41.6 s to 15.4 s**.

Every timed launch produced exactly **22,199 packed rows and 90,590,358 tokens**. The reference driver read the saved dataset and verified the order, token IDs and document boundaries. All six timed launches shared this packed digest.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The measured scope is single-file local Parquet preparation with this tokenizer, best-fit-decreasing packing and 16 workers. The general preparation path handles other tokenizer and input configurations. [Hugging Face benchmark job](https://huggingface.co/jobs/josephmayo/6b14614a5f905d98005c389f)

## Rerun on stock Halo

Run from a clean checkout inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on an RTX PRO 6000 node with 16 available CPUs. Use writable scratch outside the checkout. The checked-out branch supplies the candidate. The comparator exports and runs the stock base itself.

```bash
python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-data-processing-cpu16 \
  --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root /scratch/reference --out /scratch/ab

python scripts/benchmarks/reference/compare.py report /scratch/ab
```

To verify either revision independently, run `python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16` from its clean checkout. Compare the reported `batch_digests_sha256` to the value above.

The measured implementation is `d2b265e538a281f7380cd487998f31bd007be362`. The submission includes the raw repeat records and the exact digest. The A/B used fresh checkouts for both commits. [Public submission and stock Halo rerun steps](https://github.com/josepha-mayo/halo/blob/opt-hf-exact-prefix/competition/RERUN.md)

## Models, data and reused work

- Qwen3-4B-Instruct-2507 tokenizer at `cdbee75f17c01a7cc42f958dc650907174af0554`. [Qwen model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- FineWeb-Edu `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. Halo’s reference driver selects the fixed 100,000-document sample. [FineWeb-Edu revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
- Halo’s stock reference driver and Gigatoken 0.9.0, provided in the stock image. The measured runtime used Transformers 5.24.1, Tokenizers 0.23.1, Datasets 5.0.1 and PyArrow 24.0.0. [Halo competition branch](https://github.com/whitecircle/halo/tree/competition), [Gigatoken](https://github.com/marcelroed/gigatoken)

- [Unicode character ages](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) define the audited routing guard. [Unicode License](https://www.unicode.org/license.txt)

## Platforms used

Hugging Face Hub supplied the tokenizer and dataset. Hugging Face Jobs hosted the RTX PRO 6000 benchmarks. Codex assisted with implementation and verification. The benchmark prepares data and runs no model training.
