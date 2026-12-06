"""Parallel decoding of independent windows of a flat Parquet text column."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from struct import pack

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
    payload: int
    end: int
    uncompressed: int
    rows: int
    encoding: int
    definition_rle: bool

    @property
    def expanded(self):
        return self.uncompressed - (self.payload - self.offset)


def _page_plan(view, column, wanted_bytes):
    start = column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
    end = start + column.total_compressed_size
    if not 4 <= start <= end <= len(view):
        raise ValueError("Column chunk extends beyond the input")
    cursor = start
    dictionary = None
    current = []
    frames = []
    accepted = 0
    window_bytes = 0
    while cursor < end:
        h, payload = _read_struct(view, cursor)
        stop = payload + h[3]
        if not cursor < payload <= stop <= end or h[2] < 0:
            raise ValueError("Invalid Parquet page range")
        if h[1] == 2 and cursor == start and column.has_dictionary_page and stop == column.data_page_offset:
            dictionary = _Page(cursor, payload, stop, h[2] + payload - cursor, 0, 0, False)
        elif h[1] in (0, 3):
            page = h[5] if h[1] == 0 else h[8]
            rows = page[1] if h[1] == 0 else page[3]
            encoding = page[2] if h[1] == 0 else page[4]
            if not rows > 0 or (h[1] == 3 and rows != page[1]):
                raise ValueError("Page does not consist of complete non-repeated rows")
            # Only PLAIN v1 frames can bypass Arrow. v2 definitions have a different layout.
            if h[1] == 3 and encoding == _ENCODING["PLAIN"]:
                encoding = -1
            current.append(
                _Page(cursor, payload, stop, h[2] + payload - cursor, rows, encoding, h[1] == 0 and page.get(3) == 3)
            )
            accepted += rows
            window_bytes += h[2] + payload - cursor
            if window_bytes >= wanted_bytes:
                frames.append(tuple(current))
                current = []
                window_bytes = 0
        else:
            raise ValueError("Unsupported column page type or dictionary layout")
        cursor = stop
    if current:
        frames.append(tuple(current))
    if accepted != column.num_values or bool(dictionary) != column.has_dictionary_page:
        raise ValueError("Page coverage disagrees with the Parquet footer")
    return dictionary, frames


def decode_text_frame(pages, *, source, column, nullable, dictionary):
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
        result = pqf.read(use_threads=False).column(0)
        return result.chunk(0) if result.num_chunks == 1 else result.combine_chunks()


def decode_ordered_frames(frames, workers, decode):
    """Keep workers busy and restore source order after scheduling large frames first."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            ordinal: pool.submit(decode, frame)
            for ordinal, frame in sorted(
                enumerate(frames), key=lambda item: sum(page.uncompressed for page in item[1]), reverse=True
            )
        }
        for ordinal in range(len(frames)):
            yield jobs.pop(ordinal).result()


def independent_text_pages(parquet: pq.ParquetFile, name: str, workers: int):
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
        # Leave enough independent work for the scheduler to absorb uneven
        # page sizes and short worker stalls near the end of the stream.
        wanted_bytes = max(1, column.total_uncompressed_size // max(32, workers * 6))
        dictionary, frames = _page_plan(view, column, wanted_bytes)
    except (IndexError, KeyError, ValueError):
        return None
    if len(frames) < 2:
        return None
    return view, column, spec.max_definition_level == 1, dictionary, frames
