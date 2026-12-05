"""Read, tokenize and pack ordered groups from a single local Parquet file."""

import logging
import multiprocessing
import os
import threading
import traceback
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
from glob import has_magic
from itertools import chain, islice, repeat
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_connections
from pathlib import Path
from queue import Empty, Full
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset
from datasets.table import MemoryMappedTable, concat_tables

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, pack_document_batch, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_page_batches import MappedTextParquet, parallel_text_batches
from halo.data.preprocessed.stream_encoded_lists import encode_bfd_documents, pack_arrow_bfd
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import QwenRawTextEncoder

logger = logging.getLogger(__name__)

# Read a small prefix during startup, then decode remaining batches as workers pack.
_READ_BATCH_ROWS = PACK_BATCH_ROWS
_PREFETCH_BYTES = 224 * 1024**2
_MIN_PREFETCH_BYTES = 96 * 1024**2
_MIN_PREFETCH_BATCHES = 6

# Forked children inherit the immutable prefix and compiled encoder.
worker_encoder: QwenRawTextEncoder | None = None
worker_text: pa.ChunkedArray | None = None

type PackedTextInputs = tuple[list[pa.Array], Iterator[pa.Array]]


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
        parquet = MappedTextParquet(str(source))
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


def _accepted_batches(parquet: pq.ParquetFile, text_column: str, *, page_workers: int = 1) -> Iterator[pa.Array]:
    values_iter = parallel_text_batches(parquet, text_column, page_workers)
    if values_iter is None:
        batches = parquet.iter_batches(batch_size=_READ_BATCH_ROWS, columns=[text_column], use_threads=False)
        values_iter = (batch.column(0) for batch in batches)
    else:
        logger.info("Decoding independent Parquet page ranges with %d workers", page_workers)
    for values in values_iter:
        keep = pc.not_equal(values, "")
        if values.null_count or not pc.all(keep).as_py():
            values = pc.filter(values, keep)
        yield values


def _prepare_inputs(parquet: pq.ParquetFile, text_column: str, ready: threading.Event) -> PackedTextInputs:
    batches = _accepted_batches(parquet, text_column)
    chunks = []
    total = 0
    while total < _PREFETCH_BYTES:
        if ready.is_set() and (len(chunks) >= _MIN_PREFETCH_BATCHES or total >= _MIN_PREFETCH_BYTES):
            break
        values = next(batches, None)
        if values is None:
            break
        chunks.append(values)
        total += values.nbytes
    return chunks, batches


@contextmanager
def prefetch_packed_text(
    parquet: pq.ParquetFile, text_column: str
) -> Iterator[tuple[Future[PackedTextInputs], threading.Event]]:
    """Decode while tokenizer startup can hide the cost, then join before any worker forks."""
    ready = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(_prepare_inputs, parquet, text_column, ready)
        try:
            yield future, ready
        finally:
            ready.set()


def _ordered_groups(
    prefix: pa.ChunkedArray, remaining: Iterator[pa.Array]
) -> Iterator[tuple[int, int] | pa.ChunkedArray]:
    """Keep full packing batches intact even when input batches contain rejected documents."""
    shared_rows = len(prefix) // PACK_BATCH_ROWS * PACK_BATCH_ROWS
    for start in range(0, shared_rows, PACK_BATCH_ROWS):
        yield start, PACK_BATCH_ROWS

    tail = prefix.slice(shared_rows)
    for values in remaining:
        merged = pa.chunked_array([*tail.chunks, values], type=values.type)
        end = len(merged) // PACK_BATCH_ROWS * PACK_BATCH_ROWS
        for start in range(0, end, PACK_BATCH_ROWS):
            yield merged.slice(start, PACK_BATCH_ROWS)
        tail = merged.slice(end)
    if len(tail):
        yield tail


def _stage_group(group: pa.ChunkedArray, target: Path) -> None:
    table = pa.table({"text": group})
    with pa.ipc.new_stream(target, table.schema) as writer:
        writer.write_table(table)


def _put_group(records, stopped, item: tuple[str, Path | str | None]) -> bool:
    while not stopped.is_set():
        try:
            records.put(item, timeout=0.1)
            return True
        except Full:
            continue
    return False


def _stage_parquet_inputs(parquet: pq.ParquetFile, text_column: str, scratch: str, records, stopped) -> None:
    """Decode Arrow outside the tokenizer's interpreter and stage source-order packing groups."""
    try:
        prefix = pa.chunked_array([], type=parquet.schema_arrow.field(text_column).type)
        groups = _ordered_groups(
            prefix, _accepted_batches(parquet, text_column, page_workers=min(4, available_cpu_count()))
        )
        for index, group in enumerate(groups):
            if stopped.is_set():
                return
            assert isinstance(group, pa.ChunkedArray)
            path = Path(scratch) / f"text-{index:06d}.arrow"
            _stage_group(group, path)
            if not _put_group(records, stopped, ("group", path)):
                return
        _put_group(records, stopped, ("done", None))
    except Exception:
        _put_group(records, stopped, ("error", traceback.format_exc()))
    finally:
        parquet.close()
        if stopped.is_set():
            # The consumer can exit early. Do not join the producer's blocked queue feeder.
            records.cancel_join_thread()
        records.close()


def _staged_groups(process, records) -> Iterator[Path]:
    while True:
        try:
            state, payload = records.get(timeout=0.1)
        except Empty:
            if process.exitcode is not None:
                raise RuntimeError(
                    f"Parquet reader exited ({process.exitcode}) before it finished staging input"
                ) from None
            continue
        if state == "done":
            return
        if state == "error":
            raise RuntimeError(f"Parquet reader failed to stage input:\n{payload}")
        assert isinstance(payload, Path)
        yield payload


@contextmanager
def stage_parquet_inputs(
    parquet: pq.ParquetFile, config: PreprocessingConfig, scratch: str
) -> Iterator[Iterator[Path]]:
    """Overlap the tokenizer with an independently scheduled, bounded Parquet reader."""
    context = multiprocessing.get_context("fork")
    workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    # Read ahead while the tokenizers compile and the packing processes start.
    records = context.Queue(maxsize=4 * workers)
    stopped = context.Event()
    process = context.Process(
        target=_stage_parquet_inputs, args=(parquet, config.text_field, scratch, records, stopped), daemon=True
    )
    process.start()
    try:
        yield _staged_groups(process, records)
    finally:
        stopped.set()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
        records.close()


def _initialize_worker(encoder: QwenRawTextEncoder, shared_text: pa.ChunkedArray | None) -> None:
    global worker_encoder, worker_text
    worker_encoder = encoder
    worker_text = shared_text
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_group(group: Path | tuple[int, int], eos_token_id: int, max_length: int, output_path: Path) -> int:
    assert worker_encoder is not None
    if isinstance(group, tuple):
        assert worker_text is not None
        text = worker_text.slice(*group)
    else:
        with pa.memory_map(str(group)) as source, pa.ipc.open_stream(source) as reader:
            text = reader.read_all().column(0)
        group.unlink()
    if isinstance(worker_encoder, QwenRawTextEncoder) and max_length <= 65536:
        array = text.chunk(0) if text.num_chunks == 1 else text.combine_chunks()
        packed = pack_arrow_bfd(array, worker_encoder, eos_token_id, max_length)
    else:
        tokens = encode_bfd_documents(text.to_pylist(), worker_encoder, eos_token_id, max_length)
        packed = pack_document_batch(pa.table({"input_ids": tokens}), max_length, "bfd")
    with pa.ipc.new_stream(output_path, packed.schema) as writer:
        writer.write_table(packed)
    return len(text)


type PackingTask = tuple[Path, Path]


def _run_packing_worker(
    worker_pipe: Connection,
    coordinator_pipe: Connection,
    encoder: QwenRawTextEncoder,
    eos_token_id: int,
    max_length: int,
    first: PackingTask,
) -> None:
    coordinator_pipe.close()
    _initialize_worker(encoder, None)
    with worker_pipe:
        task: PackingTask | None = first
        while task is not None:
            source, output = task
            try:
                rows = _write_group(source, eos_token_id, max_length, output)
            except Exception:
                worker_pipe.send((0, traceback.format_exc()))
                return
            worker_pipe.send((rows, None))
            task = worker_pipe.recv()


def _pack_staged_groups(
    groups: Iterator[Path],
    encoder: QwenRawTextEncoder,
    eos_token_id: int,
    max_length: int,
    scratch: str,
    worker_count: int,
) -> tuple[int, list[Path]]:
    """Give each fork its first batch immediately, then dispatch on completion."""
    context = multiprocessing.get_context("fork")
    processes, outputs = {}, []
    accepted = 0

    def tasks() -> Iterator[PackingTask]:
        for index, group in enumerate(groups):
            output = Path(scratch) / f"packed-{index:06d}.arrow"
            outputs.append(output)
            yield group, output

    ordered = tasks()
    try:
        for task in islice(ordered, worker_count):
            parent, child = context.Pipe()
            process = context.Process(
                target=_run_packing_worker,
                args=(child, parent, encoder, eos_token_id, max_length, task),
            )
            with child:
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
            processes[parent] = process
        active = set(processes)
        for next_task in chain(ordered, repeat(None, len(active))):
            pipe = wait_connections(active)[0]
            try:
                rows, error = pipe.recv()
            except EOFError:
                raise RuntimeError("Parquet packing worker exited before completing its group") from None
            if error is not None:
                raise RuntimeError(f"Parquet packing worker failed:\n{error}")
            accepted += rows
            pipe.send(next_task)
            if next_task is None:
                active.remove(pipe)
    except BaseException:
        for process in processes.values():
            if process.is_alive():
                process.kill()
        raise
    finally:
        for pipe, process in processes.items():
            pipe.close()
            process.join()
            process.close()
    return accepted, outputs


def stream_packed_text(
    parquet: pq.ParquetFile,
    encoder: QwenRawTextEncoder,
    config: PreprocessingConfig,
    eos_token_id: int,
    scratch: str,
    *,
    staged_inputs: Iterator[Path] | None = None,
) -> Dataset:
    """Overlap Parquet decoding, native encoding and packed Arrow writes in source order."""
    started = perf_counter()
    rows = parquet.metadata.num_rows
    max_workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    outputs = []
    accepted = 0
    prepare_workers = encoder.prepare_for_fork if isinstance(encoder, QwenRawTextEncoder) else encoder.prepare
    # The reader joins before fork, so children inherit only immutable Arrow buffers.
    if staged_inputs is None:
        with prefetch_packed_text(parquet, config.text_field) as (source, ready):
            prepare_workers()
            ready.set()
            chunks, remaining = source.result()
        shared_text = pa.chunked_array(chunks, type=parquet.schema_arrow.field(config.text_field).type)
        inputs = _ordered_groups(shared_text, remaining)
    else:
        prepare_workers()
        shared_text = None
    max_groups = (rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
    workers = min(max_workers, max_groups)
    logger.info("Streaming %d Parquet documents through %d ordered packing workers", rows, workers)
    if staged_inputs is not None:
        logger.info("Parquet reader process feeds ordered Arrow groups to packing workers")
        accepted, outputs = _pack_staged_groups(
            staged_inputs, encoder, eos_token_id, config.max_length, scratch, workers
        )
    elif workers:
        assert shared_text is not None
        logger.info("Shared %.1f MiB of prefetched text with packing workers", shared_text.nbytes / 1024**2)
        pending = set()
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
                payload = group
                if isinstance(group, pa.ChunkedArray):
                    payload = Path(scratch) / f"text-{index:06d}.arrow"
                    _stage_group(group, payload)
                pending.add(pool.submit(_write_group, payload, eos_token_id, config.max_length, output))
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
