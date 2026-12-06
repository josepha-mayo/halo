"""Parity for the optional native path's routing and ordered packing."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from halo.data.preprocessed.stream_encoded_lists import _bfd_layout
from halo.model_loading._native_arrow.backend import ArrowTokenizer
from halo.model_loading._native_arrow.routing import route_stock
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
