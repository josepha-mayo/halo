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
    _Page,
    _read_struct,
    decode_ordered_frames,
    independent_text_pages,
)
from halo.data.preprocessed.stream_parquet_buffers import TEXT_SLOT_BYTES, SharedText, SharedTextSpans
from halo.model_loading._native_arrow.routing import (
    copy_and_route_qwen_spans,
    locate_qwen_span_hazards,
    route_qwen_spans,
    route_stock,
    span_copy_available,
    span_routing_available,
)

try:
    _LIB = CDLL(str(Path(__file__).with_name("_plain_parquet_spans.so")))
    _SPANS = _LIB.halo_plain_string_spans
    _SPANS.argtypes = (c_void_p, c_size_t, c_void_p, c_size_t, c_size_t, c_int, c_void_p)
    _SPANS.restype = c_int
except (OSError, AttributeError):
    _SPANS = None


@dataclass(frozen=True, slots=True)
class ParquetTextPage:
    """A compressed page backed by the producer’s input map."""

    mapped: pa.Buffer
    column: pq.ColumnChunkMetaData
    nullable: bool
    dictionary: _Page | None
    page: _Page

    def decode_with_arrow(self) -> pa.ChunkedArray:
        decoded = _decode_frame(
            (self.page,),
            source=memoryview(self.mapped).cast("B"),
            column=self.column,
            nullable=self.nullable,
            dictionary=self.dictionary,
        )
        keep = pc.not_equal(decoded, "")
        if decoded.null_count or not pc.all(keep).as_py():
            decoded = pc.filter(decoded, keep)
        return pa.chunked_array([decoded])


def parquet_text_pages(parquet: pq.ParquetFile, name: str, workers: int) -> Iterator[ParquetTextPage] | None:
    if _SPANS is None or not span_routing_available():
        return None
    plan = independent_text_pages(parquet, name, workers)
    if plan is None:
        return None
    view, column, nullable, dictionary, frames = plan
    if not any(page.encoding == 0 for frame in frames for page in frame):
        return None
    mapped = pa.py_buffer(view)
    return (ParquetTextPage(mapped, column, nullable, dictionary, page) for frame in frames for page in frame)


def share_plain_page(
    page: ParquetTextPage, storage: mmap, slot: int, *, include_hazards: bool = False
) -> SharedTextSpans | None:
    if _SPANS is None or page.page.encoding != 0:
        return None
    header, payload = _read_struct(memoryview(page.mapped).cast("B"), page.page.offset)
    if header[1] != 0:
        return None
    rows = page.page.rows
    bounds_bytes = rows * 2 * np.dtype(np.int64).itemsize
    data_bytes = header[2]
    if bounds_bytes + data_bytes > TEXT_SLOT_BYTES:
        return None
    start = slot * TEXT_SLOT_BYTES
    bounds = np.frombuffer(storage, dtype=np.int64, count=rows * 2, offset=start).reshape(rows, 2)
    data = np.frombuffer(storage, dtype=np.uint8, count=data_bytes, offset=start + bounds_bytes)
    ok = _SPANS(
        page.mapped.address + payload,
        page.page.end - payload,
        data.ctypes.data,
        data_bytes,
        rows,
        int(page.nullable),
        bounds.ctypes.data,
    )
    if not ok:
        return None

    keep = bounds[:, 0] != bounds[:, 1]
    if not keep.all():
        rows = int(np.count_nonzero(keep))
        bounds[:rows] = bounds[keep]
    if include_hazards:
        locations = locate_qwen_span_hazards(data, bounds[:rows])
        if locations is not None:
            stock_rows = np.flatnonzero(locations)
            return SharedTextSpans(
                slot, rows, bounds_bytes, data_bytes, tuple(stock_rows.tolist()),
                tuple((locations[stock_rows] - 1).tolist()),
            )
    stock = np.empty(rows, dtype=np.bool_)
    if not route_qwen_spans(data, bounds[:rows], stock):
        return None
    return SharedTextSpans(slot, rows, bounds_bytes, data_bytes, tuple(np.flatnonzero(stock).tolist()))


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
