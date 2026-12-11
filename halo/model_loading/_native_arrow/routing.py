"""Fast equivalent of the audited Qwen Unicode and added-token guard."""

import ctypes
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from halo.model_loading.qwen_unicode_guard import QWEN3_ADDED_TOKEN_PREFIX, QWEN3_UNICODE9_FALLBACK


def _blocked_bmp() -> bytes:
    character_class, marker = QWEN3_UNICODE9_FALLBACK.split("]|", 1)
    if marker != QWEN3_ADDED_TOKEN_PREFIX or marker != r"<(?:\||/?t)":
        raise ValueError("Unsupported marker guard")
    ranges = re.compile(r"\\x\{([a-f0-9]+)\}(?:-\\x\{([a-f0-9]+)\})?")
    blocked = bytearray(8192)
    supplementary = None
    spans = list(ranges.finditer(character_class[1:]))
    if "".join(span[0] for span in spans) != character_class[1:]:
        raise ValueError("Unsupported codepoint guard")
    for span in spans:
        left, right = int(span[1], 16), int(span[2] or span[1], 16)
        if left > 0xFFFF:
            if supplementary is not None:
                raise ValueError("Unsupported supplementary ranges")
            supplementary = left, right
            continue
        for codepoint in range(left, right + 1):
            blocked[codepoint >> 3] |= 1 << (codepoint & 7)
    if supplementary != (0x10000, 0x10FFFF):
        raise ValueError("Unsupported supplementary range")
    return bytes(blocked)


try:
    _LIBRARY = ctypes.CDLL(str(Path(__file__).with_name("_routing.so")))
    _ROUTE = _LIBRARY.halo_route_qwen
    _ROUTE.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
    )
    _ROUTE.restype = ctypes.c_int
    _BLOCKED = _blocked_bmp()
except (AttributeError, IndexError, OSError, ValueError):
    _ROUTE = None


try:
    _COPY_ROUTE = _LIBRARY.halo_copy_qwen_spans
    _COPY_ROUTE.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
        ctypes.c_void_p,
    )
    _COPY_ROUTE.restype = ctypes.c_int
except (NameError, AttributeError):
    _COPY_ROUTE = None


try:
    _ROUTE_SPANS = _LIBRARY.halo_route_qwen_spans
    _ROUTE_SPANS.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
    )
    _ROUTE_SPANS.restype = ctypes.c_int
except (NameError, AttributeError):
    _ROUTE_SPANS = None


try:
    _ROUTE_HAZARDS = _LIBRARY.halo_route_qwen_span_hazards
    _ROUTE_HAZARDS.argtypes = _ROUTE_SPANS.argtypes
    _ROUTE_HAZARDS.restype = ctypes.c_int
except (NameError, AttributeError):
    _ROUTE_HAZARDS = None


def span_routing_available() -> bool:
    """Check the native routing ISA without reading document bytes."""
    return _ROUTE is not None and _ROUTE_SPANS is not None and bool(_ROUTE_SPANS(None, 0, None, 0, _BLOCKED, None))


def route_qwen_spans(source: np.ndarray, bounds: np.ndarray, route: np.ndarray) -> bool:
    assert _ROUTE_SPANS is not None
    return bool(
        _ROUTE_SPANS(source.ctypes.data, len(source), bounds.ctypes.data, len(bounds), _BLOCKED, route.ctypes.data)
    )


def qwen_span_hazard_bitmap() -> bytes | None:
    """Expose the same Unicode9 guard used by the producer and native fragments."""
    return _BLOCKED if _ROUTE is not None and _ROUTE_HAZARDS is not None else None


def locate_qwen_span_hazards(source: np.ndarray, bounds: np.ndarray) -> np.ndarray | None:
    """Return the first hazardous byte plus one, with zero for native rows."""
    if _ROUTE is None or _ROUTE_HAZARDS is None:
        return None
    locations = np.empty(len(bounds), dtype=np.int64)
    if _ROUTE_HAZARDS(
        source.ctypes.data, len(source), bounds.ctypes.data, len(bounds), _BLOCKED, locations.ctypes.data
    ):
        return locations
    return None


def span_copy_available() -> bool:
    return _ROUTE is not None and _COPY_ROUTE is not None


def copy_and_route_qwen_spans(
    source: np.ndarray,
    bounds: np.ndarray,
    target: np.ndarray,
    offsets: np.ndarray,
    used: ctypes.c_size_t,
    route: np.ndarray,
) -> int:
    """Copy a span batch and classify each document from the same source bytes."""
    assert _COPY_ROUTE is not None
    return _COPY_ROUTE(
        source.ctypes.data,
        len(source),
        bounds.ctypes.data,
        len(bounds),
        target.ctypes.data,
        len(target),
        offsets.ctypes.data,
        ctypes.byref(used),
        _BLOCKED,
        route.ctypes.data,
    )


def _route_arrow(values: pa.Array) -> np.ndarray | None:
    if not len(values) or values.null_count or _ROUTE is None:
        return None
    _, offset_buffer, source = values.buffers()
    dtype = np.dtype(np.int64 if pa.types.is_large_string(values.type) else np.int32)
    offsets = np.frombuffer(offset_buffer, dtype=dtype, count=len(values) + 1, offset=values.offset * dtype.itemsize)
    offsets = offsets.astype(np.int64, copy=False)
    result = np.empty(len(values), dtype=np.bool_)
    if _ROUTE(source.address, source.size, offsets.ctypes.data, len(values), _BLOCKED, result.ctypes.data):
        return result
    return None


def route_stock(values: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Classify the same positions as Arrow's Unicode regex on UTF-8 text."""
    if isinstance(values, pa.ChunkedArray):
        return (
            np.concatenate([route_stock(chunk) for chunk in values.chunks]) if values.num_chunks else np.empty(0, bool)
        )
    native = _route_arrow(values)
    if native is not None:
        return native
    return pc.match_substring_regex(values, QWEN3_UNICODE9_FALLBACK).to_numpy(zero_copy_only=False)
