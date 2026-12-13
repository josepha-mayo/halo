# Halo's optional native Arrow encoder

This optional Linux x86-64 extension derives from Gigatoken 0.9.0 under the MIT license. Halo loads it from the checkout. It builds tokenizer tables from the verified model files during the preparation call. The repository contains no precomputed tokenizer tables or corpus outputs. The output fallback on other platforms is the ordinary Halo path.

Rebuild from the [Gigatoken 0.9.0 source distribution](https://pypi.org/project/gigatoken/0.9.0/#files) with SHA-256 `5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f`. Set `HALO_ARROW_SOURCE` to this directory. Inside the unpacked Gigatoken tree, use Python 3.12, Rust nightly 2026-12-05 and the commands below.

```sh
patch -p1 < "$HALO_ARROW_SOURCE/gigatoken-0.9.0.patch"
cp "$HALO_ARROW_SOURCE/halo_arrow.rs" "$HALO_ARROW_SOURCE/halo_parquet_plain.rs" src/
cc -O3 -fPIC -c "$HALO_ARROW_SOURCE/routing.c" -o "$PWD/routing.o"
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_STRIP=symbols \
  cargo rustc --release --lib --locked --features pyo3/extension-module -- -C link-arg="$PWD/routing.o"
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

For guarded fallback text, the native extension applies the audited literal added-token rules,
Oniguruma's stock split pattern, and the same Unicode 9 NFC implementation as
Hugging Face Tokenizers 0.23.1. It passes borrowed pieces directly to the existing
BPE tables, with the stock Python splitter available when the native extension
is unavailable. See [the dependency licenses](FALLBACK-LICENSES.txt). BFD packing
preserves FIFO ties and output order.

The loader parses vocabulary and merges concurrently and borrows unescaped JSON
strings. It validates the ranks while decoding raw vocabulary bytes. The audited
encoder omits the reverse vocabulary, which the generic ignore-merges path uses.

The competition binary exposes only the Arrow entry point. The remaining
Gigatoken Python entry point is omitted at link time to meet the 10 MB file limit.


For flat Snappy v1 PLAIN pages, the raw-text route keeps a private window per worker.
Each completed document passes UTF-8 validation and the audited Qwen eligibility guard before
either the fast encoder or stock fragment rules append IDs and EOS to the final vector.
A document may span several 32 KiB tiles. The window retains at least 64 KiB of available
history and any incomplete row. A page that requests unavailable history or fails validation
discards all provisional output and falls back to Arrow. A dictionary is streamed directly only when all rows are present and each decoded index
is its row ordinal. The ordinary Arrow reader handles other dictionary pages. Output columns retain physical order and immutable all-one masks.
The [Snappy license](SNAP-LICENSE.txt) covers the snap crate used to check stream lengths.

## Qwen rank graph

The optional rank graph contains the byte permutation and two little-endian
32-bit parent IDs per merge. Its recipe needs only the pinned tokenizer.
From the checkout root rebuild it with the following command.

```sh
python halo/model_loading/_canonical_bpe/compile_edges.py "$TOKENIZER_JSON" halo/model_loading/_canonical_bpe/edges.bin
```

Every launch authenticates the original tokenizer and the graph before using
the specialized constructor. Missing or corrupt graphs use the JSON loader.
The rank array and pretoken cache are constructed in memory during loading.
The encoder follows parents in rank order. It reconstructs only keys of up
to 15 bytes since longer strings always use the general merge path. The
encoder-only object has no reverse vocabulary and must not be used for decoding.
No corpus input, document encodings or previously filled caches are included.
