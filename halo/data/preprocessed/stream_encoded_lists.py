"""Build the clipped token lists consumed by the streaming BFD packer."""

import re
from collections import defaultdict, deque

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from halo.model_loading._native_arrow.routing import route_stock
from halo.model_loading.tokenizer_backend import QWEN3_FALLBACK_CHARS, QwenRawTextEncoder

_QWEN_WORD_BOUNDARY = re.compile(r"(?<=[A-Za-z0-9]) (?=[A-Za-z0-9])")
_QWEN_WORD_BOUNDARY_BYTES = re.compile(rb"(?<=[A-Za-z0-9]) (?=[A-Za-z0-9])")
_BOUNDARY_WINDOW = 256


def _split_stock_document(text: str) -> list[str]:
    """Try to isolate fallback characters at proven Qwen pretoken boundaries."""
    fragments = []
    start = 0
    for match in QWEN3_FALLBACK_CHARS.finditer(text):
        if match.start() < start:
            continue

        # Before an ASCII alnum-space-alnum separator's space, the left pretoken has ended.
        # Keep that space on the right, where NFC and the audited whitespace-free added tokens
        # cannot join it to the preceding document fragment.
        left = start
        for cut in _QWEN_WORD_BOUNDARY.finditer(text, max(start, match.start() - _BOUNDARY_WINDOW), match.start()):
            left = cut.start()
        next_cut = _QWEN_WORD_BOUNDARY.search(text, match.end(), match.end() + _BOUNDARY_WINDOW)
        end = next_cut.start() if next_cut is not None else len(text)
        if left > start:
            fragments.append(text[start:left])
        fragments.append(text[left:end])
        if end == len(text):
            return fragments
        start = end

    if start < len(text):
        fragments.append(text[start:])
    return fragments or [text]


def _partition_document_fragments(
    texts: list[str], encoder: QwenRawTextEncoder
) -> tuple[list[str], list[int], list[int], list[int]]:
    """Return fragments in document order, route indices, and cumulative document boundaries."""
    _, stock = encoder.partition(texts)
    if not stock:
        return texts, list(range(len(texts))), [], list(range(len(texts) + 1))

    stock_documents = set(stock)
    fragments, bulk, fallback, candidates = [], [], [], []
    doc_boundaries = [0]
    for index, text in enumerate(texts):
        start = len(fragments)
        if index in stock_documents:
            parts = _split_stock_document(text)
            fragments.extend(parts)
            if len(parts) > 1:
                candidates.extend(range(start, len(fragments)))
            else:
                fallback.append(start)
        else:
            fragments.append(text)
            bulk.append(start)
        doc_boundaries.append(len(fragments))

    candidate_bulk, candidate_stock = encoder.partition([fragments[index] for index in candidates])
    bulk.extend(candidates[index] for index in candidate_bulk)
    fallback.extend(candidates[index] for index in candidate_stock)
    bulk.sort()
    fallback.sort()
    return fragments, bulk, fallback, doc_boundaries


def encode_bfd_documents(texts: list[str], encoder: QwenRawTextEncoder, eos_id: int, max_length: int) -> pa.ListArray:
    """Encode documents in order, skipping a distant suffix only after proving the kept prefix is complete."""
    if max_length < 1:
        raise ValueError("BFD sequence length must be positive.")
    cutoff = max(2048, max_length * 11 // 2)
    candidates = {}
    for index, text in enumerate(texts):
        if len(text) <= cutoff:
            continue
        boundary = _QWEN_WORD_BOUNDARY.search(text, cutoff, cutoff + _BOUNDARY_WINDOW)
        if boundary is not None:
            candidates[index] = text[: boundary.start()]
    if not candidates:
        return _encode_bfd_documents(texts, encoder, eos_id, max_length)

    prefix_texts = texts.copy()
    for index, text in candidates.items():
        prefix_texts[index] = text
    packed = _encode_bfd_documents(prefix_texts, encoder, eos_id, max_length)
    offsets = packed.offsets.to_numpy()
    ids = packed.values.to_numpy()
    retry = [
        index
        for index in candidates
        if offsets[index + 1] - offsets[index] < max_length or ids[offsets[index + 1] - 1] == eos_id
    ]
    if not retry:
        return packed

    # A short prefix may have inserted EOS. Retokenize those complete documents and restore their original positions.
    originals = _encode_bfd_documents([texts[index] for index in retry], encoder, eos_id, max_length)
    chunks = []
    start = 0
    for position, index in enumerate(retry):
        if index > start:
            chunks.append(packed.slice(start, index - start))
        chunks.append(originals.slice(position, 1))
        start = index + 1
    if start < len(packed):
        chunks.append(packed.slice(start))
    return pa.concat_arrays(chunks)


def _encode_bfd_documents(texts: list[str], encoder: QwenRawTextEncoder, eos_id: int, max_length: int) -> pa.ListArray:
    """Encode accepted documents in order and keep the BFD prefix of each EOS-terminated sequence."""
    fragments, bulk, stock, doc_boundaries = _partition_document_fragments(texts, encoder)
    fragment_lengths = np.empty(len(fragments), dtype=np.int64)
    if bulk:
        bulk_offsets, bulk_ids = encoder.encode_bulk_flat([fragments[i] for i in bulk])
        fragment_lengths[bulk] = np.diff(bulk_offsets)
    if stock:
        stock_ids = encoder.encode_stock([fragments[i] for i in stock])
        fragment_lengths[stock] = [len(ids) for ids in stock_ids]

    fragment_offsets = np.zeros(len(fragments) + 1, dtype=np.int64)
    np.cumsum(fragment_lengths, out=fragment_offsets[1:])
    doc_offsets = fragment_offsets[doc_boundaries]
    lengths = np.diff(doc_offsets)
    kept = np.minimum(lengths, max_length)
    needs_eos = lengths < max_length
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    np.cumsum(kept + needs_eos, out=offsets[1:])
    if offsets[-1] > np.iinfo(np.int32).max:
        raise OverflowError("Packed input batch exceeds the Arrow list offset range.")
    values = np.empty(offsets[-1], dtype=np.int32)
    values[offsets[1:][needs_eos] - 1] = eos_id

    # Clip fragments within the complete document's token prefix, and append EOS only once.
    fragment_documents = np.repeat(np.arange(len(texts)), np.diff(doc_boundaries))
    position_in_doc = fragment_offsets[:-1] - doc_offsets[fragment_documents]
    fragment_kept = np.minimum(fragment_lengths, np.maximum(kept[fragment_documents] - position_in_doc, 0))
    starts = offsets[fragment_documents] + position_in_doc
    if bulk:
        for index, begin in zip(bulk, bulk_offsets[:-1], strict=True):
            length = fragment_kept[index]
            start = starts[index]
            values[start : start + length] = bulk_ids[begin : begin + length]
    if stock:
        for index, ids in zip(stock, stock_ids, strict=True):
            length = fragment_kept[index]
            start = starts[index]
            values[start : start + length] = ids[:length]

    return pa.ListArray.from_arrays(offsets.astype(np.int32), pa.array(values))


def _bfd_layout(lengths: np.ndarray, capacity: int) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Place documents in stable descending order, with FIFO ties for each bin capacity."""
    sorted_doc_ids = np.argsort(-lengths, kind="stable").tolist()
    remaining_mask = 1 << capacity
    open_bins = defaultdict(deque)
    doc_bins = []
    sizes = lengths.tolist()
    for doc_idx in sorted_doc_ids:
        length = sizes[doc_idx]
        acceptable = remaining_mask >> length
        space = length + (acceptable & -acceptable).bit_length() - 1
        if space == capacity:
            ids = []
            doc_bins.append(ids)
        else:
            queue = open_bins[space]
            ids = queue.popleft()
            if not queue:
                remaining_mask ^= 1 << space
        ids.append(doc_idx)
        remaining = space - length
        if remaining:
            open_bins[remaining].append(ids)
            remaining_mask |= 1 << remaining

    document_indices = [i for ids in doc_bins for i in ids]
    doc_dest_lengths = lengths[document_indices]
    doc_dest_offsets = np.concatenate(([0], np.cumsum(doc_dest_lengths, dtype=np.int32))).astype(np.int32)
    bin_doc_offsets = np.concatenate(([0], np.cumsum([len(ids) for ids in doc_bins], dtype=np.int32))).astype(np.int32)
    return document_indices, doc_dest_lengths, doc_dest_offsets, bin_doc_offsets


def _packed_table(values: np.ndarray, lengths: np.ndarray, offsets: np.ndarray, bins: np.ndarray) -> pa.Table:
    packed_ids = pa.ListArray.from_arrays(offsets[bins], pa.array(values))
    packed_lengths = pa.ListArray.from_arrays(bins, pa.array(lengths))
    return pa.table({"input_ids": packed_ids, "seq_lengths": packed_lengths})


def pack_bfd_documents(tokens: pa.ListArray, capacity: int) -> pa.Table:
    """Pack a contiguous array of tokenized documents."""
    src_offsets = tokens.offsets.to_numpy()
    document_indices, doc_dest_lengths, doc_dest_offsets, bin_doc_offsets = _bfd_layout(np.diff(src_offsets), capacity)
    values = np.empty(doc_dest_offsets[-1], dtype=np.int32)
    src = tokens.values.to_numpy()
    for doc, start, end in zip(
        document_indices, doc_dest_offsets[:-1].tolist(), doc_dest_offsets[1:].tolist(), strict=True
    ):
        values[start:end] = src[src_offsets[doc] : src_offsets[doc + 1]]
    return _packed_table(values, doc_dest_lengths, doc_dest_offsets, bin_doc_offsets)


def _encode_direct_arrow(
    values: pa.Array, encoder: QwenRawTextEncoder, capacity: int | None, rows: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    _, offsets_buffer, bytes_buffer = values.buffers()
    dtype = np.dtype(np.int64 if pa.types.is_large_string(values.type) else np.int32)
    offsets = np.frombuffer(offsets_buffer, dtype=dtype, count=len(values) + 1, offset=values.offset * dtype.itemsize)
    assert encoder.arrow_encoder is not None
    return encoder.arrow_encoder.encode_arrow(
        np.frombuffer(bytes_buffer, dtype=np.uint8), offsets.astype(np.int64, copy=False), rows, capacity
    )


def _encode_arrow_strings(
    values: pa.Array, encoder: QwenRawTextEncoder, capacity: int, rows: np.ndarray | None = None
) -> list[np.ndarray]:
    """Gather byte offsets, never a second full Arrow text column."""
    _, offsets_buffer, bytes_buffer = values.buffers()
    dtype = np.dtype(np.int64 if pa.types.is_large_string(values.type) else np.int32)
    offsets = np.frombuffer(offsets_buffer, dtype=dtype, count=len(values) + 1, offset=values.offset * dtype.itemsize)
    chars = memoryview(bytes_buffer)
    starts = offsets[:-1] if rows is None else offsets[rows]
    stops = offsets[1:] if rows is None else offsets[rows + 1]
    ends = stops.copy()
    cutoff = max(2048, capacity * 9 // 2)
    for index in np.flatnonzero(stops - starts > cutoff):
        limit = int(starts[index]) + cutoff
        boundary = _QWEN_WORD_BOUNDARY_BYTES.search(chars, limit, min(int(stops[index]), limit + _BOUNDARY_WINDOW))
        if boundary is not None:
            ends[index] = boundary.start()

    ids = encoder.encode_bulk_documents(
        bytes(chars[left:right]) for left, right in zip(starts.tolist(), ends.tolist(), strict=True)
    )
    # At an ASCII alnum-space-alnum cut, the space starts a new Qwen
    # pretoken. Keep it on the right. These rows passed the normalization
    # and added-token guard, so no cross-cut merge or rewrite is possible.
    short = [i for i in np.flatnonzero(ends != stops) if len(ids[i]) < capacity]
    for i in short:
        cursor, stop = int(ends[i]), int(stops[i])
        chunks = [ids[i]]
        remaining = capacity - len(ids[i])
        while cursor < stop and remaining:
            # Many long articles need just a few more tokens. Limit each
            # continuation without assuming a fixed number of bytes per token.
            # No safe cut means the full remaining document must be encoded.
            limit = cursor + max(1024, 6 * remaining)
            cut = stop
            if limit < stop:
                boundary = _QWEN_WORD_BOUNDARY_BYTES.search(chars, limit, min(stop, limit + _BOUNDARY_WINDOW))
                if boundary is not None:
                    cut = boundary.start()
            (tail,) = encoder.encode_bulk_documents((bytes(chars[cursor:cut]),))
            chunks.append(tail[:remaining])
            remaining -= len(chunks[-1])
            cursor = cut
        ids[i] = np.concatenate(chunks)
    return ids


def pack_arrow_bfd(
    group: pa.Array,
    encoder: QwenRawTextEncoder,
    eos_id: int,
    capacity: int,
    *,
    stock_positions: tuple[int, ...] | None = None,
) -> pa.Table:
    """Route Arrow documents without materializing audited text and write their tokens in packed order."""
    if stock_positions is None:
        needs_stock = route_stock(group)
    else:
        needs_stock = np.zeros(len(group), dtype=np.bool_)
        needs_stock[list(stock_positions)] = True
    native_rows = np.flatnonzero(~needs_stock)
    stock_rows = np.flatnonzero(needs_stock)
    lengths = np.empty(len(group), dtype=np.int32)
    direct = getattr(encoder, "arrow_encoder", None)
    if len(native_rows):
        selected = native_rows if len(stock_rows) else None
        if direct is not None:
            native_offsets, native_flat = _encode_direct_arrow(group, encoder, capacity, selected)
            native_lengths = np.diff(native_offsets)
        else:
            native_ids = _encode_arrow_strings(group, encoder, capacity, selected)
            native_lengths = np.fromiter(map(len, native_ids), dtype=np.int32, count=len(native_ids))
        native_kept = np.minimum(native_lengths, capacity)
        needs_eos = native_lengths < capacity
        lengths[native_rows] = native_kept + needs_eos
    if len(stock_rows):
        stock = pc.take(group, pa.array(stock_rows)).to_pylist()
        stock_tokens = encode_bfd_documents(stock, encoder, eos_id, capacity)
        stock_offsets = stock_tokens.offsets.to_numpy()
        stock_ids = stock_tokens.values.to_numpy()
        lengths[stock_rows] = np.diff(stock_offsets)

    if direct is None:
        order, packed_lengths, packed_offsets, bins = _bfd_layout(lengths, capacity)
    else:
        order, packed_lengths, packed_offsets, bins = direct.layout(lengths, capacity)
    destination = np.empty(len(group), dtype=np.int32)
    destination[order] = packed_offsets[:-1]
    values = np.empty(packed_offsets[-1], dtype=np.int32)
    if len(native_rows):
        starts = destination[native_rows]
        values[starts[needs_eos] + native_kept[needs_eos]] = eos_id
        if direct is not None:
            direct.scatter(native_offsets, native_flat, starts, values.view(np.uint32))
        else:
            for start, count, ids in zip(starts.tolist(), native_kept.tolist(), native_ids, strict=True):
                values[start : start + count] = ids[:count]
    if len(stock_rows):
        for start, left, right in zip(destination[stock_rows], stock_offsets[:-1], stock_offsets[1:], strict=True):
            values[start : start + right - left] = stock_ids[left:right]
    return _packed_table(values, packed_lengths, packed_offsets, bins)
