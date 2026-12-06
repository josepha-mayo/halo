"""Expose PLAIN Parquet text spans before making a contiguous Arrow text buffer."""

from collections.abc import Iterator
from ctypes import CDLL, c_int, c_size_t, c_void_p
from dataclasses import dataclass, replace
from mmap import mmap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from halo.data.preprocessed.parquet_page_batches import (
    _decode_frame,
    _read_struct,
    decode_ordered_frames,
    independent_text_pages,
)
from halo.data.preprocessed.stream_parquet_buffers import TEXT_SLOT_BYTES, SharedText
from halo.model_loading._native_arrow.routing import copy_and_route_qwen_spans, route_stock, span_copy_available

try:
    _LIB = CDLL(str(Path(__file__).with_name("_plain_parquet_spans.so")))
    _SPANS = _LIB.halo_plain_string_spans
    _SPANS.argtypes = (c_void_p, c_size_t, c_void_p, c_size_t, c_size_t, c_int, c_void_p)
    _SPANS.restype = c_int
except (OSError, AttributeError):
    _SPANS = None


@dataclass(frozen=True, slots=True)
class _TextSpans:
    data: np.ndarray
    bounds: np.ndarray

    def __len__(self) -> int:
        return len(self.bounds)

    def slice(self, first: int, stop: int) -> "_TextSpans":
        return _TextSpans(self.data, self.bounds[first:stop])


type TextGroup = tuple[_TextSpans, ...]


def _spans_from_arrow(values: pa.Array) -> _TextSpans:
    keep = pc.not_equal(values, "")
    if values.null_count or not pc.all(keep).as_py():
        values = pc.filter(values, keep)
    _, offsets, data = values.buffers()
    index = np.frombuffer(offsets, dtype=np.int32, count=len(values) + 1, offset=values.offset * 4)
    bounds = np.stack((index[:-1], index[1:]), axis=1, dtype=np.int64)
    return _TextSpans(np.frombuffer(data, dtype=np.uint8), bounds)


def _ordered_span_groups(chunks: Iterator[list[_TextSpans]], batch_rows: int) -> Iterator[TextGroup]:
    parts = []
    count = 0
    for chunk in chunks:
        for spans in chunk:
            start = 0
            while start < len(spans):
                stop = min(len(spans), start + batch_rows - count)
                parts.append(spans.slice(start, stop))
                count += stop - start
                start = stop
                if count == batch_rows:
                    yield tuple(parts)
                    parts.clear()
                    count = 0
    if parts:
        yield tuple(parts)


def parquet_span_groups(
    parquet: pq.ParquetFile, name: str, workers: int, batch_rows: int
) -> Iterator[TextGroup] | None:
    """Try the direct PLAIN-page reader, with Arrow handling other page encodings."""
    if _SPANS is None or not span_copy_available():
        return None
    plan = independent_text_pages(parquet, name, workers)
    if plan is None:
        return None
    view, column, nullable, dictionary, frames = plan
    source = pa.py_buffer(view)

    def decode(frame):
        chunks = []
        for page in frame:
            header, payload = _read_struct(view, page.offset)
            if header[1] == 0 and page.encoding == 0:
                data = np.empty(header[2], dtype=np.uint8)
                bounds = np.empty((page.rows, 2), dtype=np.int64)
                ok = _SPANS(
                    source.address + payload,
                    page.end - payload,
                    data.ctypes.data,
                    len(data),
                    page.rows,
                    int(nullable),
                    bounds.ctypes.data,
                )
                if ok:
                    keep = bounds[:, 0] != bounds[:, 1]
                    chunks.append(_TextSpans(data, bounds if keep.all() else bounds[keep]))
                    continue
            values = _decode_frame((page,), source=view, column=column, nullable=nullable, dictionary=dictionary)
            chunks.append(_spans_from_arrow(values))
        return chunks

    return _ordered_span_groups(decode_ordered_frames(frames, workers, decode), batch_rows)


def share_span_text(group: TextGroup, storage: mmap, slot: int) -> SharedText | None:
    """Copy each decompressed document directly into its final shared Arrow slot."""
    rows = sum(map(len, group))
    start = slot * TEXT_SLOT_BYTES
    offsets_bytes = (rows + 1) * np.dtype(np.int32).itemsize
    offsets = np.frombuffer(storage, dtype=np.int32, count=rows + 1, offset=start)
    data = np.frombuffer(storage, dtype=np.uint8, count=TEXT_SLOT_BYTES - offsets_bytes, offset=start + offsets_bytes)
    row = 0
    used = c_size_t()
    stock = np.empty(rows, dtype=np.bool_)
    routed = True
    for spans in group:
        width = len(spans)
        ok = copy_and_route_qwen_spans(spans.data, spans.bounds, data, offsets[row:], used, stock[row : row + width])
        if not ok:
            return None
        routed &= ok == 1
        row += width
    offsets[-1] = used.value
    shared = SharedText(slot, rows, offsets_bytes, used.value, False)
    if not routed:
        stock = route_stock(shared.read(storage))
    return replace(shared, stock_rows=tuple(np.flatnonzero(stock).tolist()))


def span_group_to_arrow(group: TextGroup) -> pa.ChunkedArray:
    """Materialize an oversized group for the existing disk-staging fallback."""
    texts = (memoryview(spans.data)[start:stop].tobytes().decode() for spans in group for start, stop in spans.bounds)
    return pa.chunked_array([pa.array(texts, type=pa.string())])
