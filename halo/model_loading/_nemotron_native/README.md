# Native Nemotron byte-level tokenization

Halo enables this optional Linux x86-64 extension when the tokenizer JSON matches the audited NVIDIA Nemotron 3.5 Lightning asset. The extension loads the explicit BPE merge ranks and builds its caches during the run. It emits Arrow-compatible offsets and IDs and uses the ordinary Hugging Face path on unsupported platforms.

To rebuild from the [Gigatoken 0.9.0 source distribution](https://pypi.org/project/gigatoken/0.9.0/#files), verify SHA-256 `5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f`. Set `HALO_NEMOTRON_SOURCE` to this directory. Run these commands inside the unpacked Gigatoken tree with Python 3.12 and Rust nightly 2026-12-05.

```sh
patch -p1 < "$HALO_NEMOTRON_SOURCE/gigatoken-0.9.0.patch"
cp "$HALO_NEMOTRON_SOURCE/halo_arrow.rs" "$HALO_NEMOTRON_SOURCE/halo_parquet_plain.rs" src/
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo build --release --lib --locked --features pyo3/extension-module
cp target/release/libgigatoken_rs.so "$HALO_NEMOTRON_SOURCE/_halo_gigatoken.abi3.so"
```
