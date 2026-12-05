"""Read, tokenize and pack ordered groups from a single local Parquet file."""

import logging
import multiprocessing
import os
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from glob import has_magic
from itertools import chain
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, pack_document_batch, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.stream_encoded_lists import encode_bfd_documents
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import QwenRawTextEncoder

logger = logging.getLogger(__name__)

# A forked child inherits the compiled model before its serial Rust worker is used.
worker_encoder: QwenRawTextEncoder | None = None


def open_stream_parquet(path: str, config: PreprocessingConfig, test_size: float | None) -> pq.ParquetFile | None:
    """Open a local flat input with the same text interpretation as the HF loader."""
    if (
        test_size
        or config.mode != "text"
        or config.is_vlm
        or not config.pack_sequences
        or config.packing_strategy != "bfd"
        or not config.append_eos
        or config.num_shards != 1
        or config.max_length < 1
        or config.trust_remote_code
        or config.tokenizer_backend != "hf"
        or resolve_map_num_proc(config.num_proc) <= 1
        or available_cpu_count() <= 1
        or threading.current_thread() is not threading.main_thread()
        or "fork" not in multiprocessing.get_all_start_methods()
        or multiprocessing.get_start_method(allow_none=True) not in (None, "fork")
    ):
        return None
    source_type, _, filename = parse_dataset_source(path)
    source = Path(filename)
    if source_type != "local" or source.suffix != ".parquet" or has_magic(filename) or not source.is_file():
        return None

    try:
        parquet = pq.ParquetFile(source, memory_map=True)
    except (OSError, pa.ArrowInvalid):
        return None
    schema = parquet.schema_arrow
    index = schema.get_field_index(config.text_field)
    if (
        index < 0
        or b"huggingface" in (schema.metadata or {})
        or set(schema.names).intersection(VLM_IMAGE_COLUMNS)
        or schema.field(index).type not in (pa.string(), pa.large_string())
        or parquet.metadata.num_rows == 0
    ):
        parquet.close()
        return None
    return parquet


def _text_groups(parquet: pq.ParquetFile, text_column: str) -> Iterator[list[str]]:
    """Yield groups of accepted documents, including groups spanning input batch boundaries."""
    pending: list[str] = []
    for batch in parquet.iter_batches(batch_size=PACK_BATCH_ROWS, columns=[text_column], use_threads=False):
        values = batch.column(0)
        # The filter skips nulls, and unlike strip() it keeps whitespace documents.
        pending.extend(pc.filter(values, pc.not_equal(values, "")).to_pylist())
        if len(pending) >= PACK_BATCH_ROWS:
            yield pending[:PACK_BATCH_ROWS]
            pending = pending[PACK_BATCH_ROWS:]
    if pending:
        yield pending


def _initialize_worker(encoder: QwenRawTextEncoder) -> None:
    global worker_encoder
    worker_encoder = encoder
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_group(texts: list[str], eos_token_id: int, max_length: int, output_path: Path) -> int:
    assert worker_encoder is not None
    tokens = encode_bfd_documents(texts, worker_encoder, eos_token_id, max_length)
    packed = pack_document_batch(pa.table({"input_ids": tokens}), max_length, "bfd")
    with pa.ipc.new_stream(output_path, packed.schema) as writer:
        writer.write_table(packed)
    return len(texts)


def stream_packed_text(
    parquet: pq.ParquetFile,
    encoder: QwenRawTextEncoder,
    config: PreprocessingConfig,
    eos_token_id: int,
    scratch: str,
) -> Dataset:
    """Overlap Parquet decoding, native encoding and packed Arrow writes in source order."""
    started = perf_counter()
    rows = parquet.metadata.num_rows
    max_workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    max_groups = (rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
    workers = min(max_workers, max_groups)
    outputs = []
    accepted = 0
    groups = _text_groups(parquet, config.text_field)
    logger.info("Streaming %d Parquet documents through %d ordered packing workers", rows, workers)
    # The reader thread joins before forking. The same iterator stays with the producer.
    with ThreadPoolExecutor(max_workers=1) as reader:
        first = reader.submit(next, groups, None)
        encoder.prepare()
        first_group = first.result()
    inputs = chain((first_group,), groups) if first_group is not None else ()
    pending = deque()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_initialize_worker,
        initargs=(encoder,),
    ) as pool:
        for index, group in enumerate(inputs):
            if len(pending) == 2 * workers:
                accepted += pending.popleft().result()
            output = Path(scratch) / f"packed-{index:06d}.arrow"
            outputs.append(output)
            pending.append(pool.submit(_write_group, group, eos_token_id, config.max_length, output))
        while pending:
            accepted += pending.popleft().result()

    if not accepted:
        raise ValueError(
            f"Every example in the 'train' split was dropped during tokenization ({rows} → 0). "
            f"Check that text_field={config.text_field!r} contains nonempty strings."
        )
    report_rejected_rows(rows, accepted, "streaming tokenization of 'train' (raw text)")
    result = concatenate_datasets([Dataset.from_file(str(p)) for p in outputs])
    logger.info("Streamed, packed and staged %d documents in %.3f s", accepted, perf_counter() - started)
    return result
