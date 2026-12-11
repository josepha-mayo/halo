# Rebuild the Gemma tokenizer extension

Start with the [Gigatoken 0.9.0 source distribution](https://pypi.org/project/gigatoken/0.9.0/#files) at SHA-256 `5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f`. Use Python 3.12 and Rust nightly 2026-12-05 (`rustc 1.102.0-nightly`, commit `61893d563`). The bundled extension runs on Linux x86-64.

From the unpacked Gigatoken directory, set `HALO_GEMMA_SOURCE` to the absolute path to `halo/model_loading/_gemma_native` in the Halo checkout.

```sh
patch -p1 < "$HALO_GEMMA_SOURCE/gigatoken-0.9.0.patch"
cp "$HALO_GEMMA_SOURCE/halo_arrow.rs" "$HALO_GEMMA_SOURCE/halo_parquet_plain.rs" src/
mkdir -p src/halo_arrow
cp "$HALO_GEMMA_SOURCE/gemma_loader.rs" src/halo_arrow/
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo build --release --lib --locked --features pyo3/extension-module
cp target/release/libgigatoken_rs.so "$HALO_GEMMA_SOURCE/_halo_gigatoken.abi3.so"
```

The official checkout uses the bundled extension with SHA-256 `c88c46a174dcf3f7696722c0283654381b068613671941bdde447eeeb45fde4a`. The scanner prefetches cache entries in groups of up to 64 units and then encodes in document order. One cache line holds each key and its encoded value. The scanner computes safe raw block boundaries before queuing the cache probes. On a short ASCII cache miss, the native encoder initializes symbols and their first merge ranks from a compact table derived from the model's actual merges. For spans with at most 32 symbols, newly adjacent symbols use the graph when available. The general path uses the original ranked map. It builds the Gemma tokenizer from the public model files during preparation, and the Hugging Face path handles other tokenizer assets and dataset formats.

The Arrow adapter derives boundary safety from every token spelling and keeps a direct index of Unicode scalars for initializing symbols. The standard loader remains available for other JSON layouts. The primary cache holds full short keys and moves displaced entries to a secondary map. Longer keys live in a byte arena with a full byte comparison on each hash match. Worker buffers are released with the GIL unlocked before the frame pool joins.

The loader splits the merge array at pair boundaries in the supported JSON layout. It converts each shard to integer edges, rejoins those in source order and builds two indexes in parallel. A per-left-token adjacency table drives a bit set of live pairs for units with at most 32 symbols. The general ranked map handles larger units. Both representations preserve rank order, with the leftmost position breaking ties.
