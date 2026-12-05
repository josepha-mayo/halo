"""Read, tokenize and pack ordered groups from a single local Parquet file."""

import logging
import multiprocessing
import os
import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from glob import has_magic
from itertools import chain
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from datasets.table import MemoryMappedTable, concat_tables

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, pack_document_batch, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.stream_encoded_lists import encode_bfd_documents
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import QwenRawTextEncoder

logger = logging.getLogger(__name__)

# Keep the shared decoded UTF-8 buffer bounded. Larger inputs keep the streaming producer.
_SHARED_TEXT_MAX_BYTES = 512 * 1024**2
_SHARED_TEXT_BATCH_ROWS = 8 * PACK_BATCH_ROWS

# A forked child inherits immutable data and the compiled model before the Rust worker is used.
worker_encoder: QwenRawTextEncoder | None = None
worker_text: pa.ChunkedArray | None = None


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
        parquet = pq.ParquetFile(source, memory_map=True, pre_buffer=False)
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


def _text_batches(parquet: pq.ParquetFile, text_column: str, rows: int) -> Iterator[pa.Array]:
    for batch in parquet.iter_batches(batch_size=rows, columns=[text_column], use_threads=False):
        yield batch.column(0)


def _text_groups(batches: Iterable[pa.Array]) -> Iterator[list[str]]:
    """Yield groups of accepted documents, including groups spanning input batch boundaries."""
    pending: list[str] = []
    for values in batches:
        # Strings are the only accepted input type. Empty and null drop, whitespace survives.
        pending.extend(filter(None, values.to_pylist()))
        for start in range(0, len(pending) - PACK_BATCH_ROWS + 1, PACK_BATCH_ROWS):
            yield pending[start : start + PACK_BATCH_ROWS]
        pending = pending[len(pending) // PACK_BATCH_ROWS * PACK_BATCH_ROWS :]
    if pending:
        yield pending


def _projected_text_bytes(parquet: pq.ParquetFile, text_column: str) -> int:
    """Estimate bytes for the physical text column, even when other columns are nested."""
    metadata = parquet.metadata
    first = metadata.row_group(0)
    for index in range(first.num_columns):
        if first.column(index).path_in_schema == text_column:
            break
    else:
        return _SHARED_TEXT_MAX_BYTES + 1

    total = 0
    for group in range(metadata.num_row_groups):
        total += metadata.row_group(group).column(index).total_uncompressed_size
        if total > _SHARED_TEXT_MAX_BYTES:
            break
    return total


def _prepare_inputs(
    parquet: pq.ParquetFile, text_column: str
) -> tuple[pa.ChunkedArray | None, Iterable[list[str] | tuple[int, int]]]:
    """Keep small decoded inputs shared across forks and stream anything past the byte budget."""
    if _projected_text_bytes(parquet, text_column) <= _SHARED_TEXT_MAX_BYTES:
        chunks = []
        total = 0
        batches = _text_batches(parquet, text_column, _SHARED_TEXT_BATCH_ROWS)
        for values in batches:
            total += values.nbytes
            if total > _SHARED_TEXT_MAX_BYTES:
                # Dictionary-compressed Parquet can expand far past its footer estimate.
                return None, _text_groups(chain(chunks, (values,), batches))
            keep = pc.not_equal(values, "")
            if values.null_count or not pc.all(keep).as_py():
                values = pc.filter(values, keep)
            chunks.append(values)
        column = pa.chunked_array(chunks, type=parquet.schema_arrow.field(text_column).type)
        groups = (
            (start, min(PACK_BATCH_ROWS, len(column) - start)) for start in range(0, len(column), PACK_BATCH_ROWS)
        )
        return column, groups

    groups = _text_groups(_text_batches(parquet, text_column, PACK_BATCH_ROWS))
    first = next(groups, None)
    return None, chain((first,), groups) if first is not None else ()


def _initialize_worker(encoder: QwenRawTextEncoder, shared_text: pa.ChunkedArray | None) -> None:
    global worker_encoder, worker_text
    worker_encoder = encoder
    worker_text = shared_text
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_group(group: list[str] | tuple[int, int], eos_token_id: int, max_length: int, output_path: Path) -> int:
    assert worker_encoder is not None
    if isinstance(group, tuple):
        assert worker_text is not None
        texts = worker_text.slice(*group).to_pylist()
    else:
        texts = group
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
    outputs = []
    accepted = 0
    # The reader joins before fork, so children inherit only immutable Arrow buffers.
    with ThreadPoolExecutor(max_workers=1) as reader:
        source = reader.submit(_prepare_inputs, parquet, config.text_field)
        encoder.prepare()
        shared_text, inputs = source.result()
    group_rows = len(shared_text) if shared_text is not None else rows
    max_groups = (group_rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
    workers = min(max_workers, max_groups)
    logger.info("Streaming %d Parquet documents through %d ordered packing workers", rows, workers)
    if shared_text is not None:
        logger.info("Shared %.1f MiB of decoded text with packing workers", shared_text.nbytes / 1024**2)
    pending = set()
    if workers:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=_initialize_worker,
            initargs=(encoder, shared_text),
        ) as pool:
            for index, group in enumerate(inputs):
                if len(pending) == 2 * workers:
                    complete, pending = wait(pending, return_when=FIRST_COMPLETED)
                    accepted += sum(item.result() for item in complete)
                output = Path(scratch) / f"packed-{index:06d}.arrow"
                outputs.append(output)
                pending.add(pool.submit(_write_group, group, eos_token_id, config.max_length, output))
            accepted += sum(item.result() for item in pending)

    if not accepted:
        raise ValueError(
            f"Every example in the 'train' split was dropped during tokenization ({rows} → 0). "
            f"Check that text_field={config.text_field!r} contains nonempty strings."
        )
    report_rejected_rows(rows, accepted, "streaming tokenization of 'train' (raw text)")
    result = Dataset(concat_tables([MemoryMappedTable.from_file(str(p)) for p in outputs]))
    logger.info("Streamed, packed and staged %d documents in %.3f s", accepted, perf_counter() - started)
    return result
