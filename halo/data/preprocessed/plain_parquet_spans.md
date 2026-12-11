# Native PLAIN Parquet spans

The optional Linux x86-64 extension decodes eligible Parquet V1 PLAIN string
pages and identifies document bounds in the decompressed buffer. Arrow handles
dictionary pages, other versions and pages with unsupported definition levels.
Each packing group copies its spans into the same shared Arrow layout that the
worker normally reads. The original ordering, null and empty filtering, and
guarded tokenizer fallback apply to both paths.

On x86-64-v3 CPUs, the decoder uses AMD AOCL-Compression 6.0.1, revision
`675d5807ee07ef916eded5f088d6bcc82ba23198`, through the standard Snappy C ABI.
Other CPUs and pages AOCL declines use the original Google Snappy decoder.
The library evaluates capability at runtime and both decoders use the same
buffer bounds and Parquet validation. [Pinned AOCL source](https://github.com/amd/aocl-compression/tree/675d5807ee07ef916eded5f088d6bcc82ba23198)

Build from this directory with GCC 13 or compatible. Set `AOCL_SOURCE` and
`SNAPPY_SOURCE` to the pinned source checkouts. AMD's license and notices are
in `LICENSE.plain-parquet-aocl` and `NOTICE.plain-parquet-aocl`.

```bash
build=$(mktemp -d)
cmake -S "$AOCL_SOURCE" -B "$build/aocl" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_STATIC_LIBS=ON \
  -DAOCL_EXCLUDE_BZIP2=ON -DAOCL_EXCLUDE_LZ4=ON -DAOCL_EXCLUDE_LZ4HC=ON \
  -DAOCL_EXCLUDE_LZMA=ON -DAOCL_EXCLUDE_ZLIB=ON -DAOCL_EXCLUDE_ZSTD=ON \
  -DAOCL_TEST_COVERAGE=OFF -DBUILD_EXAMPLE=OFF -DAOCL_ENABLE_THREADS=OFF -DNATIVE_ENABLE_THREADS=OFF
cmake --build "$build/aocl" --target aocl_compression --parallel 2

flags="-march=x86-64 -Dsnappy=halo_generic_snappy"
for symbol in compress uncompress max_compressed_length uncompressed_length validate_compressed_buffer; do
  flags+=" -Dsnappy_$symbol=halo_generic_snappy_$symbol"
done
cmake -S "$SNAPPY_SOURCE" -B "$build/google" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
  -DSNAPPY_BUILD_TESTS=OFF -DSNAPPY_BUILD_BENCHMARKS=OFF "-DCMAKE_CXX_FLAGS=$flags"
cmake --build "$build/google" --parallel 2
cc -O3 -Werror -fPIC -DHALO_USE_AOCL_SNAPPY -c plain_parquet_spans.c \
  -o "$build/plain_parquet_spans.o"
c++ -shared -Wl,--exclude-libs,ALL,-z,defs -o _plain_parquet_spans.so \
  "$build/plain_parquet_spans.o" "$build/aocl/libaocl_compression.a" "$build/google/libsnappy.a"
strip --strip-unneeded _plain_parquet_spans.so
```

The original build links [Google Snappy 1.1.10](https://github.com/google/snappy/tree/dc05e026488865bc69313a68bcc03ef2e4ea8e83)
at commit `dc05e026488865bc69313a68bcc03ef2e4ea8e83`. Its BSD license is in
`LICENSE.plain-parquet-snappy`.

From this directory, set `SNAPPY_SOURCE` to that checked-out source and run:

```bash
build=$(mktemp -d)
cmake -S "$SNAPPY_SOURCE" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
  -DSNAPPY_BUILD_TESTS=OFF -DSNAPPY_BUILD_BENCHMARKS=OFF
cmake --build "$build"
cc -O3 -Werror -fPIC -c plain_parquet_spans.c -o "$build/plain_parquet_spans.o"
c++ -shared -Wl,--exclude-libs,ALL -o _plain_parquet_spans.so \
  "$build/plain_parquet_spans.o" "$build/libsnappy.a"
strip --strip-unneeded _plain_parquet_spans.so
```
