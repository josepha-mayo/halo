"""Check the deferred Parquet content fingerprint across serialization."""

import json
import pickle

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xxhash
from datasets import Dataset, load_from_disk

from halo.data.preprocessed.parquet_text_source import ParquetTextDataset, load_flat_text_parquet


@pytest.mark.cpu
def test_fingerprint_matches_eager_source_after_export(tmp_path):
    source = tmp_path / "texts.parquet"
    texts = ["one", "日本語", "", None]
    pq.write_table(pa.table({"text": texts}), source)
    expected = xxhash.xxh3_64_hexdigest(source.read_bytes())

    deferred = load_flat_text_parquet(str(source))
    assert isinstance(deferred, ParquetTextDataset)
    assert "_fingerprint" not in vars(deferred)

    copied = pickle.loads(pickle.dumps(deferred))
    assert copied._fingerprint == expected
    assert list(copied["text"]) == texts

    deferred = load_flat_text_parquet(str(source))
    eager = Dataset(deferred.data, fingerprint=expected, split="train")
    destinations = [tmp_path / "deferred", tmp_path / "eager"]
    for dataset, dest in zip((deferred, eager), destinations, strict=True):
        dataset.save_to_disk(str(dest))
        state = json.loads((dest / "state.json").read_text())
        assert state["_fingerprint"] == expected

    restored, control = (load_from_disk(str(dest)) for dest in destinations)
    assert restored._fingerprint == control._fingerprint
    assert list(restored["text"]) == texts
