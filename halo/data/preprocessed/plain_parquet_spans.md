# Native PLAIN Parquet spans

The optional Linux x86-64 extension decodes eligible Parquet V1 PLAIN string
pages and identifies document bounds in the decompressed buffer. Arrow handles
dictionary pages, other versions and pages with unsupported definition levels.
Each packing group copies its spans into the same shared Arrow layout that the
worker normally reads. The original ordering, null and empty filtering, and
guarded tokenizer fallback apply to both paths.

The extension links [Google Snappy 1.1.10](https://github.com/google/snappy/tree/dc05e026488865bc69313a68bcc03ef2e4ea8e83)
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
