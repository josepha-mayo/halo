# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: tokenization
- Reference row: gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @josepha-mayo
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo decodes local Parquet text frames while the Gemma tokenizer loads, then sends each frame through the native SentencePiece BPE encoder. The encoder keeps worker-local token caches and writes ordered Arrow columns directly. It builds the tokenizer from the pinned public asset when the job runs.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
workdir=$(mktemp -d /tmp/halo-gemma.XXXXXXXX) && python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base 70cd62be9e925056afac9b8fa005bb72573079f8 --root "$workdir/reference" --out "$workdir/artifacts" --timeout 90
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The encoder builds on [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/). See [rebuild instructions](GEMMA_NATIVE_BUILD.md) for the extension.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @josepha-mayo, 2026-12-03
