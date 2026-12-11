"""Read-only Arrow text slices shared by the Parquet producer and packing workers."""

from collections.abc import Iterator
from dataclasses import dataclass
from mmap import mmap
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import pyarrow as pa

TEXT_SLOT_BYTES = 12 * 1024**2
MAX_TEXT_SLOTS = 64


@dataclass(frozen=True, slots=True)
class SharedText:
    slot: int
    rows: int
    offsets_bytes: int
    data_bytes: int
    large: bool
    stock_rows: tuple[int, ...] | None = None

    def read(self, storage: mmap) -> pa.Array:
        start = self.slot * TEXT_SLOT_BYTES
        data_start = start + self.offsets_bytes
        view = memoryview(storage)
        return pa.Array.from_buffers(
            pa.large_string() if self.large else pa.string(),
            self.rows,
            [
                None,
                pa.py_buffer(view[start:data_start]),
                pa.py_buffer(view[data_start : data_start + self.data_bytes]),
            ],
            null_count=0,
        )


@dataclass(frozen=True, slots=True)
class SharedTextSpans:
    """Reference exact document byte ranges within a decompressed shared page."""

    slot: int
    rows: int
    bounds_bytes: int
    data_bytes: int
    stock_rows: tuple[int, ...]
    stock_hazards: tuple[int, ...] | None = None

    def read(self, storage: mmap) -> tuple[np.ndarray, np.ndarray]:
        start = self.slot * TEXT_SLOT_BYTES
        bounds = np.frombuffer(storage, dtype=np.int64, count=2 * self.rows, offset=start)
        data = np.frombuffer(storage, dtype=np.uint8, count=self.data_bytes, offset=start + self.bounds_bytes)
        return data, bounds.reshape(self.rows, 2)


type StagedSource = Path | SharedText | SharedTextSpans


@dataclass(frozen=True, slots=True)
class StagedTextInputs:
    groups: Iterator[StagedSource]
    storage: mmap
    release: Connection


def share_text(
    group: pa.ChunkedArray, storage: mmap, slot: int, stock_rows: tuple[int, ...] | None = None
) -> SharedText | None:
    """Copy each text slice into the slot once, rebasing its offsets in place."""
    large = pa.types.is_large_string(group.type)
    dtype = np.dtype(np.int64 if large else np.int32)
    offsets_bytes = (len(group) + 1) * dtype.itemsize
    data_bytes = group.nbytes - len(group) * dtype.itemsize
    if offsets_bytes + data_bytes > TEXT_SLOT_BYTES:
        return None
    start = slot * TEXT_SLOT_BYTES
    data_start = start + offsets_bytes
    output = np.frombuffer(storage, dtype=dtype, count=len(group) + 1, offset=start)
    view = memoryview(storage)
    byte_cursor, row_cursor = 0, 0
    for chunk in group.chunks:
        if not len(chunk):
            continue
        assert chunk.null_count == 0
        _, offsets, data = chunk.buffers()
        index = np.frombuffer(offsets, dtype=dtype, count=len(chunk) + 1, offset=chunk.offset * dtype.itemsize)
        first, last = int(index[0]), int(index[-1])
        next_row = row_cursor + len(chunk)
        np.subtract(index[:-1], first - byte_cursor, out=output[row_cursor:next_row])
        next_byte = byte_cursor + last - first
        view[data_start + byte_cursor : data_start + next_byte] = memoryview(data).cast("B")[first:last]
        byte_cursor, row_cursor = next_byte, next_row
    assert byte_cursor <= data_bytes
    output[-1] = byte_cursor
    return SharedText(slot, len(group), offsets_bytes, byte_cursor, large, stock_rows)
