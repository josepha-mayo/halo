"""Decode and tokenize flat local Parquet text in one ordered worker pool."""

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import local

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import Hasher

from halo.data.pipeline.nemotron_text import (
    AUDITED_NEMOTRON_TOKENIZER_SHA256,
    NemotronTokenizer,
    native_nemotron_encoder,
    nemotron_token_table,
)
from halo.data.preprocessed.parquet_page_batches import (
    MappedTextParquet,
    decode_ordered_frames,
    decode_text_frame,
    independent_text_pages,
)
from halo.data.preprocessed.parquet_text_source import ParquetTextTable
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)


def tokenize_nemotron_parquet(
    dataset: Dataset, tokenizer_path: str, text_field: str, cap: int | None, eos_id: int | None, workers: int
) -> Dataset | None:
    """Emit ordered Arrow lists with only frame descriptors sent to workers."""
    source = dataset.data
    if (
        not isinstance(source, ParquetTextTable)
        or source.source is None
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or dataset.format["columns"] != dataset.column_names
        or get_global_world_size() != 1
        or workers < 2
        or text_field not in source.column_names
        or not hasattr(NemotronTokenizer, "encode_arrow")
    ):
        return None

    with MappedTextParquet(source.source) as parquet:
        plan = independent_text_pages(parquet, text_field, workers)
        if plan is None:
            return None
        view, column, nullable, dictionary, frames = plan
        decode = partial(
            decode_text_frame,
            source=pa.py_buffer(view),
            column=column,
            nullable=nullable,
            dictionary=dictionary,
        )
        state = local()
        worker_count = min(workers, len(frames))
        bytes_per_worker = column.total_uncompressed_size // worker_count
        logger.info("Streaming %d Parquet frame groups through %d Nemotron workers", len(frames), worker_count)

        def encode(frame):
            text = decode(frame)
            native = getattr(state, "encoder", None)
            if native is None:
                model = prepared.result()
                if model is None:
                    raise RuntimeError("The verified Nemotron tokenizer changed during preparation")
                native = state.encoder = model.fork_worker(bytes_per_worker)
            if text.null_count:
                text = pc.drop_null(text)
            _, positions, values = text.buffers()
            bounds = np.frombuffer(positions, dtype=np.int32, count=len(text) + 1, offset=4 * text.offset)
            start, stop = int(bounds[0]), int(bounds[-1])
            relative = bounds - start if start else bounds
            data = values.slice(start, stop - start).to_pybytes() if stop > start else b""
            offsets, ids = native.encode_arrow(data, relative.tolist(), cap, eos_id)
            return nemotron_token_table(pa.ListArray.from_arrays(offsets, pa.array(ids.view(np.int32))))

        with ThreadPoolExecutor(max_workers=1) as startup:
            prepared = startup.submit(native_nemotron_encoder, tokenizer_path)
            tables = list(decode_ordered_frames(frames, worker_count, encode))
    key = Hasher.hash(
        (dataset._fingerprint, AUDITED_NEMOTRON_TOKENIZER_SHA256, "native-parquet-v1", text_field, cap, eos_id)
    )
    return Dataset(pa.concat_tables(tables), fingerprint=key, split=dataset.split)
