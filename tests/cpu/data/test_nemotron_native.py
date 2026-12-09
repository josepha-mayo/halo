import json
import pickle
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xxhash
from datasets import load_from_disk
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

from halo.data.preprocessed import nemotron_stream
from halo.data.preprocessed.parquet_text_source import load_flat_text_parquet

_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def test_parquet_fingerprint_is_preserved_on_copy_and_save(tmp_path):
    input_file = tmp_path / "documents.parquet"
    pq.write_table(pa.table({"text": ["abc", "café"]}), input_file)
    expected = xxhash.xxh3_64_hexdigest(input_file.read_bytes())

    dataset = load_flat_text_parquet(str(input_file))
    assert dataset is not None
    assert "_fingerprint" not in vars(dataset)
    copy = pickle.loads(pickle.dumps(dataset))
    assert copy._fingerprint == expected
    assert list(copy["text"]) == ["abc", "café"]

    dataset = load_flat_text_parquet(str(input_file))
    assert dataset is not None
    output = tmp_path / "saved"
    dataset.save_to_disk(str(output))
    assert json.loads((output / "state.json").read_text())["_fingerprint"] == expected
    assert list(load_from_disk(str(output))["text"]) == ["abc", "café"]


@pytest.fixture
def tokenizer_pair(tmp_path):
    native = pytest.importorskip("halo.model_loading._nemotron_native._halo_gigatoken")
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ab"], vocab["bc"] = 256, 257
    stock = Tokenizer(models.BPE(vocab, [("b", "c"), ("a", "b")], ignore_merges=True))
    stock.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    stock.add_special_tokens(["[e]", "[e]x", "<EOF>"])
    model_asset = tmp_path / "tokenizer.json"
    stock.save(str(model_asset), pretty=True)
    assert json.loads(model_asset.read_bytes())["model"]["ignore_merges"]
    encoder = native.NemotronTokenizer(model_asset.read_bytes())

    return stock, encoder


def test_native_nemotron_applies_explicit_merge_ranks(tokenizer_pair):
    stock, encoder = tokenizer_pair
    texts = ["abc", "[e]x abc<EOF>", "abc café\r\n２", "[e] abc ABCd", "a" * 66048]
    assert stock.encode(texts[0], add_special_tokens=False).ids == [stock.token_to_id("a"), stock.token_to_id("bc")]
    eos = stock.token_to_id("<EOF>")
    fragments = [text.encode() for text in texts]
    bounds = [0]
    for fragment in fragments:
        bounds.append(bounds[-1] + len(fragment))
    worker = encoder.fork_worker(sum(map(len, fragments)))
    template = worker.copy_worker()
    for cap in (None, 0, 4):
        offsets, values = encoder.encode_batch(texts, cap, eos)
        expected = [entry.ids[:cap] + [eos] for entry in stock.encode_batch(texts, add_special_tokens=False)]
        assert [values[start:end].tolist() for start, end in zip(offsets[:-1], offsets[1:], strict=True)] == expected
        flat_offsets, flat_values = worker.encode_arrow(b"".join(fragments), bounds, cap, eos)
        assert flat_offsets.tolist() == offsets.tolist()
        assert flat_values.tolist() == values.tolist()
        cached_offsets, cached_values = template.encode_arrow(b"".join(fragments), bounds, cap, eos)
        assert cached_offsets.tolist() == offsets.tolist()
        assert cached_values.tolist() == values.tolist()
    with pytest.raises(ValueError, match="Cannot copy"):
        template.copy_worker()


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
def test_nemotron_stream_keeps_document_order_and_masks(tmp_path, monkeypatch, tokenizer_pair, page_version):
    stock, encoder = tokenizer_pair
    choices = [None, "", "    ", "abc café", "[e]x 123", "Καλημέρα æÄß", "\u00a0", "😀 и"]
    docs = [choices[i % len(choices)] if i % 3 else f"abc {i} " * 32 for i in range(9600)]
    input_file = tmp_path / "documents.parquet"
    pq.write_table(
        pa.table({"text": docs}),
        input_file,
        use_dictionary=False,
        data_page_size=65536,
        write_batch_size=128,
        data_page_version=page_version,
    )
    dataset = load_flat_text_parquet(str(input_file))
    assert dataset is not None

    monkeypatch.setattr(nemotron_stream, "native_nemotron_encoder", lambda *_: encoder)
    calls = []
    unpack = nemotron_stream.unpack_plain_pages

    def record_unpack(*args):
        result = unpack(*args)
        calls.append(len(args[1]))
        return result

    monkeypatch.setattr(nemotron_stream, "unpack_plain_pages", record_unpack)
    eos = stock.token_to_id("<EOF>")
    cap = 9
    result = nemotron_stream.tokenize_nemotron_parquet(dataset, "audit.json", "text", cap, eos, workers=2)
    assert result is not None
    expected = [
        enc.ids[:cap] + [eos] for enc in stock.encode_batch([text for text in docs if text], add_special_tokens=False)
    ]
    assert result["input_ids"][:] == expected
    assert result["attention_mask"][:] == [[1] * len(row) for row in expected]
    assert dataset.data.source is not None
    assert bool(calls) == (page_version == "1.0")


def test_decode_queue_keeps_two_waves_ready_before_model_load():
    model = Future()
    second_wave = Event()
    lock = Lock()
    decoded = []
    frames = [(SimpleNamespace(uncompressed=size),) for size in (1, 6, 2, 7, 3, 8, 4, 5)]

    def decode(frame):
        value = frame[0].uncompressed
        with lock:
            decoded.append(value)
            if len(decoded) == 4:
                second_wave.set()
        return value

    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(
            nemotron_stream._decode_and_encode_frames, frames, 2, decode, lambda value, _: str(value), model
        )
        try:
            assert second_wave.wait(timeout=5)
            with lock:
                assert sorted(decoded) == [5, 6, 7, 8]
        finally:
            model.set_result(True)
        # Parallel decoded values return in source order.
        assert task.result(timeout=5) == ["1", "6", "2", "7", "3", "8", "4", "5"]
