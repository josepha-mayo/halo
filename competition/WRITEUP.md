# Cold Qwen3 data preparation, from 26.613 s to 2.553 s

Team lead: @josepha-mayo

We sped up Halo’s raw-text preparation for Qwen3-4B-Instruct-2507. On the official 100,000-document FineWeb-Edu row, throughput rose from **3,757.6 to 39,169.6 input rows per second**. The scored median fell from **26.613 s to 2.553 s**, a **10.424×** speedup.

## Where the time went

The Parquet reader was the largest serial cost left in our earlier streaming implementation. The optimized path starts a separate reader during tokenizer setup. A bounded queue feeds ordered Arrow groups to worker processes, where the tokenizer and best-fit-decreasing packer work on those groups as the reader decodes the next ones.

The fast path verifies the local Qwen tokenizer files and uses the Rust Gigatoken encoder for supported text. Spans requiring Hugging Face tokenizer behavior use the stock implementation. For long documents, the packer can stop at a safe boundary after it verifies that the retained prefix fills the sequence budget. The publisher links the already-written files into the standard Hugging Face Datasets layout, so the packed tokens only need one serialization pass on a filesystem that supports hard links.

## What matched

The stock and optimized revisions ran in the same Hugging Face job with 16 pinned CPUs on an RTX PRO 6000 host. Each side ran three timed repeats and a discarded warm-up. The optimized times were **2.533 s, 2.553 s, and 2.609 s**. Median launch-to-exit time fell from **40.8 s to 16.9 s**.

Every timed launch produced exactly **22,199 packed rows and 90,590,358 tokens**. The reference driver read the saved dataset and verified the order, token IDs and document boundaries. All six timed launches shared this packed digest.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The measured scope is single-file local Parquet preparation with this tokenizer, best-fit-decreasing packing and 16 workers. The general preparation path handles other tokenizer and input configurations. [Hugging Face benchmark job](https://huggingface.co/jobs/josephmayo/6b1411065f905d98005aeb32)

## Rerun on stock Halo

Run from a clean checkout inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on an RTX PRO 6000 node with 16 available CPUs. Use writable scratch outside the checkout. The checked-out branch supplies the candidate. The comparator exports and runs the stock base itself.

```bash
python scripts/benchmarks/reference/compare.py run \
  qwen3-4b-data-processing-cpu16 \
  --base f954f04cc568610049f7ce008da531ad5d620661 \
  --root /scratch/reference --out /scratch/ab

python scripts/benchmarks/reference/compare.py report /scratch/ab
```

The measured implementation is `2232ee1bc1fab44b9cc66e3bbb3ed8abdde08619`. The submission includes the raw repeat records and the exact digest. A separate clean-checkout check reproduced the digest on both commits. The candidate command took 48.035 s end to end, including the public downloads. [Clean-checkout job](https://huggingface.co/jobs/josephmayo/6b1416165f905d98005b03e2)

## Models, data and reused work

- Qwen3-4B-Instruct-2507 tokenizer at `cdbee75f17c01a7cc42f958dc650907174af0554`. [Qwen model revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- FineWeb-Edu `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. Halo’s reference driver selects the fixed 100,000-document sample. [FineWeb-Edu revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
- Halo’s stock reference driver and Gigatoken 0.9.0, provided in the stock image. The measured runtime used Transformers 5.24.1, Tokenizers 0.23.1, Datasets 5.0.1 and PyArrow 24.0.0. [Halo competition branch](https://github.com/whitecircle/halo/tree/competition), [Gigatoken](https://github.com/marcelroed/gigatoken)

## Platforms used

Hugging Face Hub supplied the tokenizer and dataset. Hugging Face Jobs hosted the RTX PRO 6000 benchmarks. Codex assisted with implementation and verification. The benchmark prepares data and runs no model training.
