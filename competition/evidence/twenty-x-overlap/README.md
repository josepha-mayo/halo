# Tokenizer startup overlap evidence

The 100,000-row Qwen3 reference test on RTX PRO 6000 with 16 pinned CPUs measured **1.541 s median and 17.387× stock**. Candidate repeats were 1.527 s, 1.557 s and 1.541 s. The stock median was 26.793 s. The ordered packed SHA-256 matched on all six timed repeats.

```text
67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee
```

The native and stock tokenizers initialize in parallel. The native route admits the audited Unicode 9 BMP alphabet and sends strings with possible added-token markers or newer Unicode to the exact stock path. Unicode character-age data is from [DerivedAge](https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt) under the [Unicode License](https://www.unicode.org/license.txt). The [stock-kit A/B job](https://huggingface.co/jobs/josephmayo/6b142385dccc34da94538913) is recorded here. The public submission is [opt-hf-exact-prefix](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix).
