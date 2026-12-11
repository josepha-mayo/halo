"""The local Parquet bake preserves ordered BFD groups and the standard artifact."""

import multiprocessing
import os
import pickle
from mmap import mmap
from struct import pack
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed import parquet_text_spans, qwen_stock_worker, stream_encoded_lists, stream_parquet
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_page_batches import MappedTextParquet, parallel_text_batches
from halo.data.preprocessed.parquet_text_spans import parquet_span_groups, share_span_text
from halo.data.preprocessed.preparation import finalize_preprocessed_splits
from halo.data.preprocessed.stream_parquet_buffers import TEXT_SLOT_BYTES, share_text


@pytest.mark.parametrize("optional", [False, True])
def test_native_parquet_spans_decode_snappy_with_exact_bounds(optional):
    read_spans = parquet_text_spans._SPANS
    if read_spans is None:
        pytest.skip("Native Linux Parquet decoder is unavailable.")

    documents = (b"", "été".encode(), b"several repeated words " * 4096, b"tail")
    definition = pack("<I2B", 2, 2 * len(documents), 1) if optional else b""
    expanded = definition + b"".join(pack("<I", len(doc)) + doc for doc in documents)
    compressed = pa.compress(expanded, codec="snappy")
    destination = np.empty(len(expanded), dtype=np.uint8)
    bounds = np.empty((len(documents), 2), dtype=np.int64)

    assert read_spans(
        compressed.address,
        compressed.size,
        destination.ctypes.data,
        len(destination),
        len(documents),
        optional,
        bounds.ctypes.data,
    )
    assert destination.tobytes() == expanded
    assert tuple(destination[left:right].tobytes() for left, right in bounds) == documents

    assert not read_spans(
        compressed.address,
        compressed.size - 1,
        destination.ctypes.data,
        len(destination),
        len(documents),
        optional,
        bounds.ctypes.data,
    )
    assert not read_spans(
        compressed.address,
        compressed.size,
        destination.ctypes.data,
        len(destination) - 1,
        len(documents),
        optional,
        bounds.ctypes.data,
    )


def _ids(text):
    return [ord(character) for character in text.strip()]


def test_routed_groups_keep_fallback_positions_across_arrow_chunks():
    inputs = [
        pa.chunked_array([["safe", "💡"], ["<", "<|special|>"]]),
        pa.chunked_array([["</t>", "also safe"], ["une lettre"]]),
    ]
    routed = list(stream_parquet._routed_groups(iter(inputs), workers=2))
    assert [group.to_pylist() for group, _ in routed] == [group.to_pylist() for group in inputs]
    assert [positions for _, positions in routed] == [(1, 3), (0,)]


class _TestEncoder:
    def prepare(self):
        pass

    def partition(self, texts):
        bulk, stock = [], []
        for index, text in enumerate(texts):
            (bulk if text.isascii() else stock).append(index)
        return bulk, stock

    def encode_bulk_flat(self, texts):
        rows = [_ids(text) for text in texts]
        offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int64)
        return offsets, np.array([token for row in rows for token in row], dtype=np.uint32)

    def encode_stock(self, texts):
        return [_ids(text) for text in texts]


class _TestTokenizer:
    def __len__(self):
        return 256


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods()
    or multiprocessing.get_start_method(allow_none=True) not in (None, "fork"),
    reason="The streaming path requires a fork context.",
)
@pytest.mark.parametrize("input_mode", ["shared_prefix", "no_prefix", "reader_process"])
def test_streaming_pack_keeps_accepted_groups_and_standard_artifact(tmp_path, monkeypatch, input_mode):
    if input_mode == "no_prefix":
        monkeypatch.setattr(stream_parquet, "_PREFETCH_BYTES", 0)
    documents = [chr(65 + index % 24) * (1 + index % 13) for index in range(PACK_BATCH_ROWS + 31)]
    documents[PACK_BATCH_ROWS - 3 : PACK_BATCH_ROWS - 3] = [
        None,
        "",
        "   ",
        "abc" * 29,
        "déjà vu",
    ]
    source = tmp_path / "text.parquet"
    pq.write_table(pa.table({"text": documents, "unused": list(range(len(documents)))}), source, row_group_size=137)
    cfg = PreprocessingConfig(
        model_name_or_path="test-tokenizer",
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=32,
        num_proc=2,
    )
    eos = 0
    guard = stream_parquet.open_stream_parquet(str(source), cfg, None)
    assert guard is not None
    scratch = tmp_path / "work"
    scratch.mkdir()

    with guard:
        if input_mode == "reader_process":
            with stream_parquet.stage_parquet_inputs(guard, cfg, str(scratch)) as staged:
                got = stream_parquet.stream_packed_text(
                    guard, _TestEncoder(), cfg, eos, str(scratch), staged_inputs=staged
                )
        else:
            got = stream_parquet.stream_packed_text(guard, _TestEncoder(), cfg, eos, str(scratch))
    stock_tokens = [_ids(document) + [eos] for document in documents if document]
    want = coordinated_pack(Dataset.from_dict({"input_ids": stock_tokens}), cfg.max_length, num_proc=1)
    assert got[:]["input_ids"] == want[:]["input_ids"]
    assert got[:]["seq_lengths"] == want[:]["seq_lengths"]

    output = tmp_path / "out"
    saved = finalize_preprocessed_splits(
        {"train": got}, _TestTokenizer(), cfg, str(output), reuse_packed_arrow=input_mode == "reader_process"
    )
    assert saved["metadata"].total_train_examples == len(want)
    assert load_from_disk(str(output))["train"][:] == got[:]


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="Packing workers use fork.")
@pytest.mark.parametrize("abrupt", [False, True])
def test_staged_worker_failure_reaches_coordinator(tmp_path, monkeypatch, abrupt):
    def fail(source, *args):
        if source.name != "input-1.arrow":
            return 1
        if abrupt:
            os._exit(17)
        raise ValueError("Invalid test group")

    monkeypatch.setattr(stream_parquet, "_write_group", fail)
    message = "exited before completing" if abrupt else "Invalid test group"
    with pytest.raises(RuntimeError, match=message):
        groups = (tmp_path / f"input-{index}.arrow" for index in range(6))
        stream_parquet._pack_staged_groups(groups, _TestEncoder(), 0, 32, str(tmp_path), 6)


def test_native_prefix_retries_when_tokens_do_not_fill_capacity():
    calls = []

    class Encoder:
        def encode_bulk_documents(self, texts):
            docs = list(texts)
            calls.extend(docs)
            return [
                np.ones(len(text) if text.startswith(b"a") else len(text) // 100, dtype=np.uint32) for text in docs
            ]

    first, second = "az " * 1500, "bz " * 1500
    group = pa.array(["ignored", first, second], type=pa.large_string()).slice(1)
    fast, retried = stream_encoded_lists._encode_arrow_strings(group, Encoder(), 64)
    assert len(calls) == 3
    assert len(calls[0]) < len(first) and len(fast) >= 64
    assert len(calls[1]) < len(second) and calls[2] == second.encode()
    assert len(retried) == len(second) // 100


def test_streaming_preserves_other_parquet_column_interpretations(tmp_path):
    source = tmp_path / "data.parquet"
    schema = pa.schema([("text", pa.string())], metadata={b"huggingface": b"{}"})
    pq.write_table(pa.Table.from_pylist([{"text": "hello"}], schema), source)
    cfg = PreprocessingConfig(
        model_name_or_path="test-tokenizer", mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=2
    )
    assert stream_parquet.open_stream_parquet(str(source), cfg, None) is None


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_parallel_parquet_pages_preserve_nulls_text_and_order(tmp_path, version, dictionary):
    path = tmp_path / "pages.parquet"
    docs = [None if i % 97 == 0 else f"{i} d’où vient ce texte?" * (1 + i % 5) for i in range(12_000)]
    table = pa.table({"number": range(len(docs)), "words": docs})
    pq.write_table(table, path, data_page_size=4096, data_page_version=version, use_dictionary=dictionary)
    with MappedTextParquet(str(path)) as parquet:
        batches = parallel_text_batches(parquet, "words", workers=3)
        assert batches is not None
        assert pa.concat_arrays(list(batches)).equals(table["words"].chunk(0))
        started = []
        batches = parallel_text_batches(parquet, "words", workers=3, during_read=lambda: started.append(True))
        assert batches is not None
        assert pa.concat_arrays(list(batches)).equals(table["words"].chunk(0))
        assert started == [True]


@pytest.mark.parametrize("data_type", [pa.string(), pa.large_string()])
def test_shared_parquet_slot_rebases_sliced_chunks(data_type):
    first = pa.array(["ignored", "ćafé", "second", "after"], type=data_type).slice(1, 2)
    second = pa.array(["before", "別", "a little longer"], type=data_type).slice(1)
    group = pa.chunked_array([first, second])
    with mmap(-1, TEXT_SLOT_BYTES) as slot:
        descriptor = share_text(group, slot, 0)
        assert descriptor is not None
        assert descriptor.read(slot).equals(group.combine_chunks())


class _RawEncoder(_TestEncoder):
    hf_tokenizer = type("Tokenizer", (), {"eos_token_id": 37})()

    def prepare_for_fork(self):
        pass

    def encode_bulk_documents(self, texts):
        return [np.asarray(_ids(text.decode()), dtype=np.uint32) for text in texts]


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods()
    or multiprocessing.get_start_method(allow_none=True) not in (None, "fork"),
    reason="Arrow tokenization uses the offline fork context.",
)
def test_arrow_tokenization_preserves_full_rows_and_masks(tmp_path, monkeypatch):

    monkeypatch.setattr(stream_parquet, "available_cpu_count", lambda: 2)
    docs = [None, ""] * (PACK_BATCH_ROWS // 2) + ["foo", " ", "word " * 4200, "café", "😀", "end"]
    dataset = Dataset.from_dict({"text": docs})
    cfg = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True, max_length=16, num_proc=2)
    raw = _RawEncoder()
    assert stream_parquet.tokenize_arrow_text(dataset, raw, cfg) is None
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        assert stream_parquet.tokenize_arrow_text(dataset.select([2, 1]), raw, cfg) is None
        assert stream_parquet.tokenize_arrow_text(dataset.with_format("numpy"), raw, cfg) is None
        result = stream_parquet.tokenize_arrow_text(dataset, raw, cfg)
        expected = [_ids(text) + [37] for text in docs if text]
        assert result[:]["input_ids"] == expected
        assert result[:]["attention_mask"] == [[1] * len(ids) for ids in expected]
        assert result.data.schema.field("attention_mask").type == pa.list_(pa.int8())
        assert result.data.schema.field("input_ids").type == pa.list_(pa.int32())


def test_flat_text_load_preserves_columns_nulls_and_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_parquet, "available_cpu_count", lambda: 2)
    monkeypatch.setattr(stream_parquet, "resolve_map_num_proc", lambda _: 2)
    source = tmp_path / "dataset.parquet"
    table = pa.table({"key": ["a", "b", "c"], "body": ["decoded", "", None]})
    pq.write_table(table, source)
    first = stream_parquet.load_flat_text_parquet(str(source))
    assert len(first) == len(table)
    assert first.column_names == table.column_names
    assert first.data._source is not None
    assert first[:] == table.to_pydict()
    assert first.data._source is None
    assert pickle.loads(pickle.dumps(first))[:] == table.to_pydict()
    assert first._fingerprint == stream_parquet.load_flat_text_parquet(str(source))._fingerprint
    pq.write_table(table.slice(1), source)
    assert first._fingerprint != stream_parquet.load_flat_text_parquet(str(source))._fingerprint
    pq.write_table(table.replace_schema_metadata({b"huggingface": b"{}"}), source)
    assert stream_parquet.load_flat_text_parquet(str(source)) is None
    pq.write_table(table.append_column("ids", pa.array([1, 2, 3])), source)
    assert stream_parquet.load_flat_text_parquet(str(source)) is None


def test_deferred_qwen_metadata_is_immutable_until_the_real_tokenizer_is_needed(monkeypatch, tmp_path):
    config = {
        "eos_token": "stop",
        "pad_token": "pad",
        "added_tokens_decoder": {"17": {"content": "stop"}, "18": {"content": "pad"}},
    }
    source = (tmp_path, b"json", config)
    calls = []

    def load(*asset):
        calls.append(asset)
        return SimpleNamespace(hf_tokenizer=SimpleNamespace(eos_token_id=17, eos_token="stop", pad_token="pad"))

    monkeypatch.setattr(qwen_stock_worker, "load_local_qwen_raw_text_encoder", load)
    proxy = qwen_stock_worker.DeferredQwenTokenizer(source)
    assert len(proxy) == 19
    assert (proxy.eos_token_id, proxy.eos_token, proxy.pad_token) == (17, "stop", "pad")
    assert not calls
    proxy.eos_token_id = 9
    assert proxy.eos_token_id == 9
    assert proxy._asset is None
    assert pickle.loads(pickle.dumps(proxy)).eos_token_id == 9
    assert calls == [source]


def test_concurrent_load_retains_every_column_after_unlink(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_parquet, "available_cpu_count", lambda: 2)
    monkeypatch.setattr(stream_parquet, "resolve_map_num_proc", lambda _: 2)
    source = tmp_path / "dataset.parquet"
    table = pa.table({"key": ["a", "b", "c"], "body": ["a", "😎", "word " * 5000]})
    pq.write_table(table, source)
    dataset = stream_parquet.load_flat_text_parquet(str(source))
    source.unlink()
    assert dataset.column_names == table.column_names
    dataset.data.install(dataset.data._decode())
    assert dataset[:] == table.to_pydict()
    assert dataset.data._source is None
    assert dataset.select([2, 0])[:] == table.take([2, 0]).to_pydict()

@pytest.mark.parametrize("has_nulls", [False, True])
def test_plain_parquet_spans_preserve_filtered_groups_and_routing(tmp_path, has_nulls):
    path = tmp_path / "plain-pages.parquet"
    docs = [f"text {i} 💡" if i % 35 == 0 else f"text {i} café" for i in range(12_000)]
    docs[99::109] = [""] * len(docs[99::109])
    if has_nulls:
        docs[103::113] = [None] * len(docs[103::113])
    pq.write_table(
        pa.table({"words": docs}), path, data_page_size=4096, data_page_version="1.0", use_dictionary=False
    )
    expected = [doc for doc in docs if doc]
    read = []
    with MappedTextParquet(str(path)) as parquet, mmap(-1, TEXT_SLOT_BYTES) as slot:
        groups = parquet_span_groups(parquet, "words", workers=3, batch_rows=703)
        if groups is None:
            pytest.skip("Optional native Parquet codec is unavailable.")
        for group in groups:
            descriptor = share_span_text(group, slot, 0)
            assert descriptor is not None
            rows = descriptor.read(slot).to_pylist()
            assert rows == expected[len(read) : len(read) + 703]
            assert descriptor.stock_rows == tuple(i for i, doc in enumerate(rows) if "💡" in doc)
            read.extend(rows)
    assert read == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
