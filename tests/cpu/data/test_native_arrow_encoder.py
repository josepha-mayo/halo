"""Parity for the optional native path's routing and ordered packing."""

import json
import struct

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from tokenizers.pre_tokenizers import ByteLevel
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX

from halo.data.preprocessed.stream_encoded_lists import _bfd_layout
from halo.model_loading._native_arrow.backend import ArrowTokenizer
from halo.model_loading._native_arrow.routing import qwen_span_hazard_bitmap, route_stock
from halo.model_loading.qwen_unicode_guard import QWEN3_UNICODE9_FALLBACK


@pytest.mark.parametrize("dtype", [pa.string(), pa.large_string()])
def test_audited_arrow_routing_keeps_slices_and_added_token_boundaries(dtype):
    documents = pa.array(
        [
            "outside",
            "a" * 31 + "<|im_start|>",
            "plain café",
            "e\u0301 and NFC",
            "a" * 31 + "</t",
            "你好🌍",
            "<a",
            "  ",
        ],
        type=dtype,
    ).slice(1)
    chunks = pa.chunked_array([documents[:3], documents[3:]])
    expected = pc.match_substring_regex(chunks, QWEN3_UNICODE9_FALLBACK).to_numpy(zero_copy_only=False)
    np.testing.assert_array_equal(route_stock(chunks), expected)


def test_nfc_guard_routes_decomposed_documents_to_stock_rules():
    texts = pa.array(["café", "cafe\u0301", "\u1100\u1161", "γ", "\u212b", "plain ASCII"])
    stock = route_stock(texts)
    np.testing.assert_array_equal(stock, [False, True, True, False, True, False])


@pytest.mark.skipif(ArrowTokenizer is None, reason="Optional native Arrow extension is unavailable.")
@pytest.mark.parametrize("capacity", [1, 16, 128, 4096, 65536])
def test_native_layout_preserves_stable_order_and_equal_capacity_ties(capacity):
    lengths = np.random.default_rng(8231).choice([0, 1, capacity // 2, capacity], size=173)
    lengths = lengths.astype(np.int32)
    expected = _bfd_layout(lengths, capacity)
    actual = ArrowTokenizer.layout(lengths, capacity)
    for want, got in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.skipif(ArrowTokenizer is None, reason="Optional native Arrow extension is unavailable.")
def test_fused_snappy_stream_handles_cross_tile_rows_and_invalid_trailers():
    StockRules = pytest.importorskip("halo.model_loading._native_arrow._halo_gigatoken").StockRules
    alphabet = sorted(ByteLevel.alphabet())
    vocab = {letter: i for i, letter in enumerate(alphabet)}
    vocab["ab"] = len(vocab)
    source = json.dumps({"model": {"vocab": vocab, "merges": [["a", "b"]]}}).encode()
    encoder = ArrowTokenizer(source)
    rules = StockRules(PRETOKENIZE_REGEX, [("<|end|>", 257)])
    blocked = qwen_span_hazard_bitmap()
    if blocked is None:
        pytest.skip("Audited Qwen routing unavailable")
    docs = ["ab", "", "word ab " * 53000, "A\u030a <|end|> 👋", "abc"]
    values = [doc.encode() for doc in docs]
    # A single all-present, width-one RLE definition run.
    raw = struct.pack("<IBB", 2, 2 * len(docs), 1)
    raw += b"".join(struct.pack("<I", len(value)) + value for value in values)
    data = pa.Codec("snappy").compress(raw, asbytes=True)

    def encode(page):
        return encoder.encode_fused(page, len(docs), True, len(raw), rules, 258, blocked)

    expected = [encoder.encode_exact_stock(doc, rules) + [258] for doc in docs if doc]
    assert encode(data[:-1]) is None
    assert encode(data + b"extra") is None
    offsets, ids = encode(data)
    assert len(offsets) == len(expected) + 1
    assert [ids[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:], strict=True)] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
