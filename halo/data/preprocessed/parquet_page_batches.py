"""Parallel decoding of independent windows of a flat Parquet text column."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from struct import pack
from threading import Event

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_INT32, _INT64, _BINARY, _LIST, _STRUCT = 5, 6, 8, 9, 12
_ENCODING = {"PLAIN": 0, "PLAIN_DICTIONARY": 2, "RLE": 3, "BIT_PACKED": 4, "RLE_DICTIONARY": 8}

# Page headers and the one-column view footer use the Parquet compact protocol.
# The page bytes themselves always go through Arrow's normal Parquet reader.


class MappedTextParquet(pq.ParquetFile):
    """Retain the mapping used to read the original footer and pages."""

    def __init__(self, path):
        self.mapping = pa.BufferReader(path) if isinstance(path, pa.Buffer) else pa.memory_map(path)
        try:
            super().__init__(self.mapping, pre_buffer=False)
        except BaseException:
            self.mapping.close()
            raise

    def close(self, force=False):
        super().close(force=True)
        self.mapping.close()


def _read_varint(view, cursor):
    result = 0
    for shift in range(0, 70, 7):
        byte = view[cursor]
        cursor += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, cursor
    raise ValueError("Invalid compact integer")


def _read_value(view, cursor, kind, depth, keep=False):
    if kind in (1, 2):
        return kind == 1, cursor
    if kind in (4, 5, 6):
        val, cursor = _read_varint(view, cursor)
        return (val >> 1) ^ -(val & 1), cursor
    if kind == 8:
        size, cursor = _read_varint(view, cursor)
        return None, cursor + size
    if kind == 3:
        return None, cursor + 1
    if kind == 7:
        return None, cursor + 8
    if kind == 12:
        return _read_struct(view, cursor, depth + 1, keep=keep)
    raise ValueError("Unsupported compact value in page header")


def _read_struct(view, cursor, depth=0, keep=True):
    if depth > 4:
        raise ValueError("Page header structures are too deeply nested")
    field = 0
    values = {}
    while tag := view[cursor]:
        cursor += 1
        delta = tag >> 4
        if delta:
            field += delta
        else:
            field, cursor = _read_value(view, cursor, 4, depth)
        value, cursor = _read_value(view, cursor, tag & 15, depth, keep=keep and depth == 0)
        if keep:
            values[field] = value
    return values, cursor + 1


def _varint(n):
    buf = bytearray()
    while n >= 128:
        buf.append((n & 127) | 128)
        n >>= 7
    buf.append(n)
    return bytes(buf)


def _number(n):
    return _varint(n << 1)


def _string(data):
    return _varint(len(data)) + data


def _list(kind, values):
    n = len(values)
    header = bytes([(min(n, 15) << 4) | kind])
    return header + (_varint(n) if n >= 15 else b"") + b"".join(values)


def _struct(*fields):
    last = 0
    buf = bytearray()
    for number, kind, payload in fields:
        delta = number - last
        if not 0 < delta < 16:
            raise ValueError("Compact footer fields out of range")
        buf.append((delta << 4) | kind)
        buf.extend(payload)
        last = number
    buf.append(0)
    return bytes(buf)


@dataclass(frozen=True, slots=True)
class _Page:
    offset: int
    end: int
    uncompressed: int
    rows: int
    encoding: int


def _page_plan(view, column, wanted_rows=6000):
    start = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
    end = start + column.total_compressed_size
    if not 4 <= start <= end <= len(view):
        raise ValueError("Column chunk extends beyond the input")
    cursor = start
    dictionary = None
    current = []
    frames = []
    accepted = 0
    window_rows = 0
    while cursor < end:
        h, payload = _read_struct(view, cursor)
        stop = payload + h[3]
        if not cursor < payload <= stop <= end or h[2] < 0:
            raise ValueError("Invalid Parquet page range")
        if h[1] == 2 and cursor == start and column.has_dictionary_page and stop == column.data_page_offset:
            dictionary = _Page(cursor, stop, h[2] + payload - cursor, 0, 0)
        elif h[1] in (0, 3):
            page = h[5] if h[1] == 0 else h[8]
            rows = page[1] if h[1] == 0 else page[3]
            encoding = page[2] if h[1] == 0 else page[4]
            if not rows > 0 or (h[1] == 3 and rows != page[1]):
                raise ValueError("Page does not consist of complete non-repeated rows")
            current.append(_Page(cursor, stop, h[2] + payload - cursor, rows, encoding))
            accepted += rows
            window_rows += rows
            if window_rows >= wanted_rows:
                frames.append(tuple(current))
                current = []
                window_rows = 0
        else:
            raise ValueError("Unsupported column page type or dictionary layout")
        cursor = stop
    if current:
        frames.append(tuple(current))
    if accepted != column.num_values or bool(dictionary) != column.has_dictionary_page:
        raise ValueError("Page coverage disagrees with the Parquet footer")
    return dictionary, frames


def _decode_frame(pages, *, source, column, nullable, dictionary, reading=None):
    if dictionary is not None and not any(p.encoding in (2, 8) for p in pages):
        dictionary = None
    dict_size = dictionary.end - dictionary.offset if dictionary else 0
    size = dict_size + pages[-1].end - pages[0].offset
    expanded = (dictionary.uncompressed if dictionary else 0) + sum(p.uncompressed for p in pages)
    rows = _number(sum(p.rows for p in pages))
    name = _string(column.path_in_schema.encode())
    schema = _list(
        _STRUCT,
        (
            _struct((4, _BINARY, _string(b"schema")), (5, _INT32, _number(1))),
            _struct(
                (1, _INT32, _number(6)),
                (3, _INT32, _number(int(nullable))),
                (4, _BINARY, name),
                (6, _INT32, _number(0)),
            ),
        ),
    )
    meta = [
        (1, _INT32, _number(6)),
        (2, _LIST, _list(_INT32, tuple(_number(_ENCODING[e]) for e in column.encodings))),
        (3, _LIST, _list(_BINARY, (name,))),
        (4, _INT32, _number(1)),
        (5, _INT64, rows),
        (6, _INT64, _number(expanded)),
        (7, _INT64, _number(size)),
        (9, _INT64, _number(4 + dict_size)),
    ]
    slices = [b"PAR1"]
    if dictionary:
        meta.append((11, _INT64, _number(4)))
        slices.append(source[dictionary.offset : dictionary.end])
    chunk = _struct((2, _INT64, _number(0)), (3, _STRUCT, _struct(*meta)))
    group = _struct((1, _LIST, _list(_STRUCT, (chunk,))), (2, _INT64, _number(expanded)), (3, _INT64, rows))
    footer = _struct(
        (1, _INT32, _number(1)), (2, _LIST, schema), (3, _INT64, rows), (4, _LIST, _list(_STRUCT, (group,)))
    )
    slices += [source[pages[0].offset : pages[-1].end], footer, pack("<I", len(footer)), b"PAR1"]
    with pa.BufferReader(b"".join(slices)) as reader, pq.ParquetFile(reader) as pqf:
        if reading is not None:
            reading.set()
        result = pqf.read(use_threads=False).column(0)
        return result.chunk(0) if result.num_chunks == 1 else result.combine_chunks()


def _decode_windows(view, column, nullable, dictionary, frames, workers, during_read=None) -> Iterator[pa.Array]:
    decode = partial(_decode_frame, source=view, column=column, nullable=nullable, dictionary=dictionary)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if during_read is not None:
            # Every independent native read releases the GIL. Start them all
            # before the callback enters an encoder constructor that holds it.
            signals = [Event() for _ in frames]
            pending = {}
            for i, frame in enumerate(frames):
                task = pool.submit(decode, frame, reading=signals[i])
                task.add_done_callback(lambda _, event=signals[i]: event.set())
                pending[i] = task
            for signal in signals:
                signal.wait()
            during_read()
        else:
            pending = {i: pool.submit(decode, frame) for i, frame in enumerate(frames[:workers])}
        for i in range(len(frames)):
            result = pending.pop(i).result()
            if i + workers < len(frames):
                pending[i + workers] = pool.submit(decode, frames[i + workers])
            yield result


def decode_ordered_frames(frames, workers, decode):
    """Keep a bounded decoder window and publish its results in page order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {i: pool.submit(decode, frame) for i, frame in enumerate(frames[:workers])}
        for i in range(len(frames)):
            result = pending.pop(i).result()
            if i + workers < len(frames):
                pending[i + workers] = pool.submit(decode, frames[i + workers])
            yield result


def independent_text_pages(parquet: pq.ParquetFile, name: str, workers: int, *, even_frames: bool = False):
    """Identify ordered independent ranges for a flat Snappy text column."""
    if not isinstance(parquet, MappedTextParquet) or parquet.num_row_groups != 1 or workers < 2:
        return None
    if parquet.schema_arrow.field(name).type != pa.string() or parquet.schema.names.count(name) != 1:
        return None
    index = parquet.schema.names.index(name)
    spec = parquet.schema.column(index)
    group = parquet.metadata.row_group(0)
    column = group.column(index)
    if (
        column.path_in_schema != name
        or column.file_path
        or column.compression != "SNAPPY"
        or column.physical_type != "BYTE_ARRAY"
        or column.num_values != group.num_rows
        or spec.max_repetition_level != 0
        or spec.max_definition_level not in (0, 1)
        or set(column.encodings) - _ENCODING.keys()
        or group.num_rows < 8000
    ):
        return None
    parquet.mapping.seek(0)
    view = memoryview(parquet.mapping.read_buffer()).cast("B")
    try:
        wanted_rows = (group.num_rows + workers - 1) // workers if even_frames else 4000
        dictionary, frames = _page_plan(view, column, wanted_rows=wanted_rows)
    except (IndexError, KeyError, ValueError):
        return None
    if len(frames) < 2:
        return None
    return view, column, spec.max_definition_level == 1, dictionary, frames


def parallel_text_batches(
    parquet: pq.ParquetFile, name: str, workers: int, *, during_read: Callable[[], None] | None = None
) -> Iterator[pa.Array] | None:
    """Return ordered independent ranges for a flat Snappy column when its pages permit it."""
    plan = independent_text_pages(parquet, name, workers, even_frames=during_read is not None)
    if plan is None:
        return None
    view, column, nullable, dictionary, frames = plan
    return _decode_windows(view, column, nullable, dictionary, frames, workers, during_read)


def identity_dictionary(view, dictionary, page, nullable):
    """Check that the dictionary itself is the ordered, all-present text stream."""
    if dictionary is None or page.encoding not in (2, 8) or not 0 < page.rows <= 65536:
        return False
    try:
        meta, payload = _read_struct(view, page.offset)
        if meta[1] != 0 or meta[2] > 1 << 20 or (nullable and meta[5].get(3) != 3):
            return False
        header, _ = _read_struct(view, dictionary.offset)
        if header[7][1] != page.rows or header[7][2] != 0:
            return False
        data = pa.decompress(view[payload : page.end], decompressed_size=meta[2], codec="snappy").to_pybytes()
        cursor = 0
        if nullable:
            length = int.from_bytes(data[:4], "little")
            run, cursor = _read_varint(data, 4)
            if run != page.rows * 2 or data[cursor] != 1 or cursor + 1 != length + 4:
                return False
            cursor += 1
        width = data[cursor]
        if not 1 <= width <= 16 or page.rows > 1 << width:
            return False
        cursor += 1
        row = 0
        while row < page.rows:
            run, cursor = _read_varint(data, cursor)
            groups = run >> 1
            if not run & 1 or not 0 < groups <= (page.rows - row + 7) // 8:
                return False
            stop = cursor + groups * width
            if stop > len(data):
                return False
            raw = np.frombuffer(data, dtype=np.uint8, count=stop - cursor, offset=cursor)
            bits = np.unpackbits(raw, bitorder="little").reshape(-1, width)
            count = min(page.rows - row, len(bits))
            expected = np.arange(row, row + count, dtype=np.uint32)
            if not np.array_equal(bits[:count] @ (1 << np.arange(width, dtype=np.uint32)), expected):
                return False
            row += count
            cursor = stop
        return cursor == len(data)
    except (IndexError, KeyError, ValueError, OSError, pa.ArrowInvalid):
        return False
