# Halo's optional native Arrow encoder

This optional Linux x86-64 extension derives from Gigatoken 0.9.0 under the MIT license. Halo loads it from the checkout. It builds tokenizer tables from the verified model files during the preparation call. The repository contains no precomputed tokenizer tables or corpus outputs. The output fallback on other platforms is the ordinary Halo path.

Rebuild from the [Gigatoken 0.9.0 source distribution](https://pypi.org/project/gigatoken/0.9.0/#files) with SHA-256 `5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f`. Set `HALO_ARROW_SOURCE` to this directory. Inside the unpacked Gigatoken tree, use Python 3.12, Rust nightly 2026-12-05 and the commands below.

```sh
patch -p1 < "$HALO_ARROW_SOURCE/gigatoken-0.9.0.patch"
cp "$HALO_ARROW_SOURCE/halo_arrow.rs" src/
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo build --release --lib --locked --features pyo3/extension-module
cp target/release/libgigatoken_rs.so "$HALO_ARROW_SOURCE/_halo_gigatoken.abi3.so"
```

The optional AVX2 routing guard uses the existing Halo Unicode rules and skips
blocks of ASCII without an added-token marker. Compile its shared library with
`gcc -O3 -fPIC -shared routing.c -o _routing.so`. The Python wrapper uses
Arrow's original regex for unsupported CPUs or input buffers.

The direct cache seed is enabled only after Halo verifies the pinned Qwen
tokenizer files. The supplied `seed_equivalent()` check verifies that regular
BPE reconstructs every short vocabulary item's original token ID. The same
verified byte strings and IDs initialize the new cache during every call.

For guarded fallback text, the stock Hugging Face NFC normalizer and
pretokenizer produce the same pieces as the full stock tokenizer. The same
native BPE merge tables encode those pieces. Literal added tokens are emitted
with their audited IDs. This avoids a separate copy of the vocabulary. The
packed path also uses a stable native best-fit-decreasing layout, preserving
FIFO ordering when two open bins have equal capacity.

The loader decodes the vocabulary and merge JSON concurrently and borrows
JSON strings when they contain no escapes. The audited encoder uses the explicit
merge pairs and stock added-token handling. It can skip the reverse vocabulary
index, which the generic encoder uses for ignore-merges mode. The pair-rank
table and vocabulary cache are constructed concurrently.

The competition binary exposes only the Arrow entry point. The remaining
Gigatoken Python entry point is omitted at link time to meet the 10 MB file limit.
