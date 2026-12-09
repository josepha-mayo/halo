"""A local Parquet table that can serve text windows before eager materialization."""

from glob import has_magic
from pathlib import Path

import pyarrow as pa
import xxhash
from datasets import Dataset, DatasetDict
from datasets.table import InMemoryTable

from halo.data.preprocessed.parquet_page_batches import MappedTextParquet
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import parse_dataset_source


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class ParquetTextTable(InMemoryTable):
    """Hold a bounded, flat Parquet table with its real schema and row count."""

    def __init__(
        self, source: pa.Buffer, schema: pa.Schema, rows: int, path: Path, identity: tuple[int, int, int, int]
    ):
        self._source = source
        self._schema = schema
        self._rows = rows
        self._path = path
        self._identity = identity

    @property
    def schema(self):
        return self._schema

    @property
    def column_names(self):
        return self._schema.names

    @property
    def num_rows(self):
        return self._rows

    @property
    def source(self):
        return self._source

    def __len__(self):
        return self._rows

    def __reduce__(self):
        return InMemoryTable, (self.table,)

    def replace_schema_metadata(self, metadata=None):
        if self.source is None:
            return super().replace_schema_metadata(metadata)
        return type(self)(self.source, self.schema.with_metadata(metadata), self._rows, self._path, self._identity)

    def materialize_dataset(self) -> Dataset:
        try:
            current = _file_identity(self._path)
        except FileNotFoundError:
            current = None
        if current != self._identity:
            return Dataset(self.table, split="train")
        dataset = load_dataset_from_source(str(self._path))
        return dataset["train"] if isinstance(dataset, DatasetDict) else dataset

    def __getattr__(self, name):
        source = self.__dict__.get("_source")
        if name not in ("table", "_batches", "_offsets") or source is None:
            raise AttributeError(name)
        with MappedTextParquet(source) as parquet:
            table = parquet.read().replace_schema_metadata(self.schema.metadata)
        if len(table) != self._rows or not table.schema.equals(self.schema, check_metadata=True):
            raise ValueError("Decoded Parquet table disagrees with its original schema or row count")
        super().__init__(table)
        self._source = None
        return self.__dict__[name]


class ParquetTextDataset(Dataset):
    """Resolve the mapped file's content fingerprint when a consumer needs it."""

    @classmethod
    def from_text_table(cls, table: ParquetTextTable, data: pa.Buffer) -> "ParquetTextDataset":
        dataset = cls(table, fingerprint="parquet", split="train")
        dataset._fingerprint_input = data
        del dataset.__dict__["_fingerprint"]
        return dataset

    @property
    def _fingerprint(self):
        state = self.__dict__
        if "_fingerprint" in state:
            return state["_fingerprint"]
        source = state.get("_fingerprint_input")
        if source is None:
            return state["_fingerprint"]

        value = xxhash.xxh3_64_hexdigest(source)
        # A format change may assign a fingerprint while the hash is running.
        value = state.setdefault("_fingerprint", value)
        state.pop("_fingerprint_input", None)
        return value

    @_fingerprint.setter
    def _fingerprint(self, value):
        self.__dict__["_fingerprint"] = value
        self.__dict__.pop("_fingerprint_input", None)

    def __getstate__(self):
        fingerprint = self._fingerprint
        state = self.__dict__.copy()
        state["_fingerprint"] = fingerprint
        return state

    def save_to_disk(self, *args, **kwargs):
        # Dataset.save_to_disk reads the fingerprint directly from __dict__.
        self._fingerprint = self._fingerprint
        return super().save_to_disk(*args, **kwargs)


def load_flat_text_parquet(path: str) -> Dataset | None:
    """Avoid materializing plain local text that a streaming consumer may read."""
    source_type, _, filename = parse_dataset_source(path)
    source = Path(filename)
    if source_type != "local" or source.suffix != ".parquet" or has_magic(filename) or not source.is_file():
        return None
    try:
        identity = _file_identity(source)
        parquet = MappedTextParquet(str(source))
    except (OSError, pa.ArrowInvalid):
        return None
    with parquet:
        schema = parquet.schema_arrow
        if (
            parquet.num_row_groups != 1
            or not parquet.metadata.num_rows
            or schema.metadata
            or len(set(schema.names)) != len(schema)
            or any(field.type != pa.string() or field.metadata for field in schema)
            or parquet.metadata.row_group(0).total_byte_size > 768 * 1024**2
        ):
            return None
        parquet.mapping.seek(0)
        data = parquet.mapping.read_buffer()
        table = ParquetTextTable(data, schema, parquet.metadata.num_rows, source, identity)
        return ParquetTextDataset.from_text_table(table, data)
