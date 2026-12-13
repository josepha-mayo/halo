"""Read, tokenize and pack ordered groups from a single local Parquet file."""

import logging
import multiprocessing
import os
import tempfile
import threading
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from glob import has_magic
from itertools import chain, islice, repeat
from mmap import mmap
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_connections
from pathlib import Path
from queue import Empty, Full
from signal import SIGKILL
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xxhash
from datasets import Dataset
from datasets.fingerprint import Hasher
from datasets.table import InMemoryTable, MemoryMappedTable, concat_tables

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    pack_document_batch,
    resolve_map_num_proc,
    scratch_map_directory,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_page_batches import (
    MappedTextParquet,
    _read_struct,
    identity_dictionary,
    parallel_text_batches,
)
from halo.data.preprocessed.parquet_text_spans import (
    ParquetTextPage,
    TextGroup,
    parquet_span_groups,
    parquet_text_pages,
    share_plain_page,
    share_span_text,
    span_group_to_arrow,
)
from halo.data.preprocessed.qwen_pretokenizer import QwenPretokenizerFallback
from halo.data.preprocessed.qwen_stock_worker import DeferredQwenTokenizer, start_qwen_split_tokenizers
from halo.data.preprocessed.stream_encoded_lists import (
    _packed_table,
    encode_arrow_documents,
    encode_bfd_documents,
    encode_shared_spans,
    pack_arrow_bfd,
)
from halo.data.preprocessed.stream_parquet_buffers import (
    MAX_TEXT_SLOTS,
    TEXT_SLOT_BYTES,
    SharedText,
    SharedTextSpans,
    StagedSource,
    StagedTextInputs,
    share_text,
)
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count
from halo.model_loading._native_arrow.backend import ArrowTokenizer
from halo.model_loading._native_arrow.routing import qwen_span_hazard_bitmap, route_stock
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
worker_storage: mmap | None = None

type PackedTextInputs = tuple[list[pa.Array], Iterator[pa.Array]]


class _FlatTextTable(InMemoryTable):
    """Expose real footer metadata before the first read of a bounded local source.

    The mapped source bytes remain owned by this table until materialization.
    Ordinary HF operations and pickling force the same complete decode as the
    concurrent preparation path. The result uses HF's ordinary batch index.
    """

    def __init__(self, source: pa.Buffer, schema: pa.Schema, rows: int, workers: int):
        self._source = source
        self._schema = schema
        self._rows = rows
        self._workers = workers

    @property
    def schema(self):
        return self._schema

    @property
    def column_names(self):
        return self._schema.names

    @property
    def num_rows(self):
        return self._rows

    def __len__(self):
        return self._rows

    def __reduce__(self):
        return InMemoryTable, (self.table,)

    def replace_schema_metadata(self, metadata=None):
        if self._source is None:
            return super().replace_schema_metadata(metadata)
        return type(self)(self._source, self.schema.with_metadata(metadata), self._rows, self._workers)

    def _decode(self, text_field=None, during_read=None) -> pa.Table:
        columns = []
        with closing(MappedTextParquet(self._source)) as parquet:
            for name in self.column_names:
                frames = parallel_text_batches(
                    parquet, name, self._workers, during_read=during_read if name == text_field else None
                )
                if frames is None:
                    columns.append(parquet.read(columns=[name], use_threads=False).column(name))
                else:
                    columns.append(pa.chunked_array(list(frames), type=pa.string()))
        return pa.Table.from_arrays(columns, schema=self.schema)

    def install(self, table: pa.Table):
        if len(table) != self._rows or not table.schema.equals(self.schema, check_metadata=True):
            raise ValueError("Decoded Parquet table disagrees with its original schema or row count")
        super().__init__(table)
        self._source = None

    def __getattr__(self, name):
        if name not in ("table", "_batches", "_offsets") or self.__dict__.get("_source") is None:
            raise AttributeError(name)
        self.install(self._decode())
        return self.__dict__[name]


class ParquetTextDataset(Dataset):
    """Resolve the mapped file's content fingerprint when a consumer needs it."""

    @classmethod
    def from_text_table(cls, table: _FlatTextTable, data: pa.Buffer) -> "ParquetTextDataset":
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
    """Load every column of a bounded, plain local text source directly into a regular HF Dataset."""
    source_type, _, filename = parse_dataset_source(path)
    source = Path(filename)
    if source_type != "local" or source.suffix != ".parquet" or has_magic(filename) or not source.is_file():
        return None
    workers = min(available_cpu_count(), resolve_map_num_proc(None))
    if workers <= 1:
        return None
    try:
        parquet = MappedTextParquet(str(source))
    except (OSError, pa.ArrowInvalid):
        return None
    with closing(parquet):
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
        # Hash the exact source bytes for the dataset fingerprint, avoiding a second
        # serialization of the decoded table. Every feature is a plain string.
        parquet.mapping.seek(0)
        source_bytes = parquet.mapping.read_buffer()
        table = _FlatTextTable(source_bytes, schema, parquet.metadata.num_rows, workers)
        return ParquetTextDataset.from_text_table(table, source_bytes)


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


def _put_group(records, stopped, item: tuple[str, StagedSource | str | None]) -> bool:
    while not stopped.is_set():
        try:
            records.put(item, timeout=0.1)
            return True
        except Full:
            continue
    return False


def _route_group(group: pa.ChunkedArray) -> tuple[pa.ChunkedArray, tuple[int, ...]]:
    stock = route_stock(group)
    return group, tuple(np.flatnonzero(stock).tolist())


def _routed_groups(
    groups: Iterator[tuple[int, int] | pa.ChunkedArray],
    workers: int,
) -> Iterator[tuple[pa.ChunkedArray, tuple[int, ...]]]:
    """Scan fallback rows concurrently while retaining source order."""
    with ThreadPoolExecutor(max_workers=workers) as routes:
        pending = deque()
        for group in groups:
            assert isinstance(group, pa.ChunkedArray)
            pending.append(routes.submit(_route_group, group))
            if len(pending) == 2 * workers:
                yield pending.popleft().result()
        for result in pending:
            yield result.result()


def _stage_parquet_inputs(
    parquet: pq.ParquetFile,
    text_column: str,
    scratch: str,
    records,
    stopped,
    storage: mmap,
    slot_count: int,
    released: Connection,
    share_plain_pages: bool,
    include_hazards: bool,
) -> None:
    """Decode Arrow outside the tokenizer's interpreter and stage source-order packing groups."""
    free = list(range(slot_count))

    def stage(group: pa.ChunkedArray | TextGroup | ParquetTextPage, index: int, slot: int) -> StagedSource:
        # The thread owns this slot until its result is handed to the consumer.
        if isinstance(group, ParquetTextPage):
            spans = share_plain_page(group, storage, slot, include_hazards=include_hazards)
            if spans is not None:
                return spans
            group = group.decode_with_arrow()
        if isinstance(group, tuple):
            shared = share_span_text(group, storage, slot)
            if shared is not None:
                return shared
            group = span_group_to_arrow(group)
        else:
            _, stock_rows = _route_group(group)
            shared = share_text(group, storage, slot, stock_rows)
            if shared is not None:
                return shared
        path = Path(scratch) / f"text-{index:06d}.arrow"
        _stage_group(group, path)
        return path

    pending = deque()

    def publish() -> bool:
        slot, task = pending.popleft()
        payload = task.result()
        if isinstance(payload, Path):
            free.append(slot)
        return _put_group(records, stopped, ("group", payload))

    try:
        page_workers = min(4, available_cpu_count())
        groups = parquet_text_pages(parquet, text_column, page_workers) if share_plain_pages else None
        if groups is None:
            groups = parquet_span_groups(parquet, text_column, page_workers, PACK_BATCH_ROWS)
        if groups is None:
            prefix = pa.chunked_array([], type=parquet.schema_arrow.field(text_column).type)
            groups = _ordered_groups(prefix, _accepted_batches(parquet, text_column, page_workers=page_workers))
        workers = max(1, min(8, available_cpu_count() // 2))
        with closing(groups), ThreadPoolExecutor(max_workers=workers) as pool:
            for index, group in enumerate(groups):
                if stopped.is_set():
                    return
                while released.poll():
                    free.append(released.recv())
                # Drain outstanding results before waiting for a returned slot.
                # This bounds memory even when downstream workers are slower.
                while not free:
                    if pending:
                        if not publish():
                            return
                    elif released.poll(0.05):
                        free.append(released.recv())
                    elif stopped.is_set():
                        return
                slot = free.pop()
                pending.append((slot, pool.submit(stage, group, index, slot)))
                if (len(pending) >= workers * 2 or pending[0][1].done()) and not publish():
                    return
            while pending:
                if not publish():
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


def _staged_groups(process, records) -> Iterator[StagedSource]:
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
        assert isinstance(payload, (Path, SharedText, SharedTextSpans))
        yield payload


@contextmanager
def stage_parquet_inputs(
    parquet: pq.ParquetFile,
    config: PreprocessingConfig,
    scratch: str,
    *,
    share_plain_pages: bool = False,
    include_hazards: bool = False,
) -> Iterator[StagedTextInputs]:
    """Overlap the tokenizer with an independently scheduled, bounded Parquet reader."""
    context = multiprocessing.get_context("fork")
    workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    # Read ahead while the tokenizers compile and the packing processes start.
    records = context.Queue(maxsize=4 * workers)
    stopped = context.Event()
    slot_count = min(MAX_TEXT_SLOTS, 4 * workers)
    released, release = context.Pipe(duplex=False)
    with released, release, mmap(-1, slot_count * TEXT_SLOT_BYTES) as storage:
        process = context.Process(
            target=_stage_parquet_inputs,
            args=(
                parquet,
                config.text_field,
                scratch,
                records,
                stopped,
                storage,
                slot_count,
                released,
                share_plain_pages,
                include_hazards,
            ),
            daemon=True,
        )
        process.start()
        try:
            yield StagedTextInputs(_staged_groups(process, records), storage, release)
        finally:
            stopped.set()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
            records.close()


def _initialize_worker(
    encoder: QwenRawTextEncoder, shared_text: pa.ChunkedArray | None, storage: mmap | None = None
) -> None:
    global worker_encoder, worker_text, worker_storage
    worker_encoder = encoder
    worker_text = shared_text
    worker_storage = storage
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _write_group(
    group: StagedSource | tuple[int, int], eos_token_id: int, max_length: int | None, output_path: Path
) -> int:
    assert worker_encoder is not None
    if isinstance(group, SharedTextSpans):
        assert worker_storage is not None and max_length is None
        source, bounds = group.read(worker_storage)
        tokenized = encode_shared_spans(
            source, bounds, group.stock_rows, worker_encoder, eos_token_id, stock_hazards=group.stock_hazards
        )
        with pa.ipc.new_stream(output_path, tokenized.schema) as writer:
            writer.write_table(tokenized)
        return len(tokenized)
    if isinstance(group, tuple):
        assert worker_text is not None
        text = worker_text.slice(*group)
    elif isinstance(group, SharedText):
        assert worker_storage is not None
        text = pa.chunked_array([group.read(worker_storage)])
    else:
        with pa.memory_map(str(group)) as source, pa.ipc.open_stream(source) as reader:
            text = reader.read_all().column(0)
        group.unlink()
    if max_length is None:
        array = text.chunk(0) if text.num_chunks == 1 else text.combine_chunks()
        if isinstance(group, SharedText):
            # The staging reader has already filtered and classified these rows.
            stock_positions = group.stock_rows
        else:
            keep = pc.not_equal(array, "")
            if array.null_count or not pc.all(keep).as_py():
                array = pc.filter(array, keep)
            stock_positions = None
        packed = encode_arrow_documents(array, worker_encoder, eos_token_id, None, stock_positions=stock_positions)
    elif isinstance(worker_encoder, QwenRawTextEncoder) and max_length <= 65536:
        array = text.chunk(0) if text.num_chunks == 1 else text.combine_chunks()
        stock_positions = group.stock_rows if isinstance(group, SharedText) else None
        packed = pack_arrow_bfd(array, worker_encoder, eos_token_id, max_length, stock_positions=stock_positions)
    else:
        tokens = encode_bfd_documents(text.to_pylist(), worker_encoder, eos_token_id, max_length)
        packed = pack_document_batch(pa.table({"input_ids": tokens}), max_length, "bfd")
    with pa.ipc.new_stream(output_path, packed.schema) as writer:
        writer.write_table(packed)
    return len(packed) if max_length is None else len(text)


type PackingTask = tuple[StagedSource | tuple[int, int], Path]
type PackingPipes = tuple[Connection, Connection, PackingTask]
_PACKING_FAMILY_SIZE = 4


def _run_packing_worker(
    worker_pipe: Connection,
    inherited_pipes: tuple[Connection, ...],
    encoder: QwenRawTextEncoder,
    storage: mmap | None,
    shared_text: pa.ChunkedArray | None,
    eos_token_id: int,
    max_length: int | None,
    first: PackingTask,
) -> None:
    for pipe in inherited_pipes:
        pipe.close()
    _initialize_worker(encoder, shared_text, storage)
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


def _start_packing_family(
    entries: list[PackingPipes],
    owned: range,
    encoder: QwenRawTextEncoder,
    storage: mmap | None,
    shared_text: pa.ChunkedArray | None,
    eos_token_id: int,
    max_length: int | None,
) -> None:
    """Fork a small family in parallel with the other packing families."""
    os.setsid()
    for index, (parent, child, _) in enumerate(entries):
        parent.close()
        if index not in owned:
            child.close()
    context = multiprocessing.get_context("fork")
    children = []
    try:
        for index in owned[1:]:
            _, child, task = entries[index]
            inherited = tuple(entries[sibling][1] for sibling in owned if sibling != index)
            process = context.Process(
                target=_run_packing_worker,
                args=(child, inherited, encoder, storage, shared_text, eos_token_id, max_length, task),
            )
            process.start()
            children.append(process)
            child.close()

        _, child, task = entries[owned.start]
        _run_packing_worker(child, (), encoder, storage, shared_text, eos_token_id, max_length, task)
    except BaseException:
        for process in children:
            if process.is_alive():
                process.kill()
        raise
    finally:
        for index in owned:
            entries[index][1].close()
        for process in children:
            process.join()
            process.close()


def _stop_packing_family(process) -> None:
    # The family calls setsid before launching any descendants. If it failed
    # before setsid, only its root needs to be stopped.
    try:
        os.killpg(process.pid, SIGKILL)
    except ProcessLookupError:
        if process.is_alive():
            process.kill()


def _pack_staged_groups(
    groups: Iterator[StagedSource | tuple[int, int]],
    encoder: QwenRawTextEncoder,
    eos_token_id: int,
    max_length: int | None,
    scratch: str,
    worker_count: int,
    *,
    storage: mmap | None = None,
    shared_text: pa.ChunkedArray | None = None,
    release: Connection | None = None,
    on_outputs_ready: Callable[[list[Path]], None] | None = None,
) -> tuple[int, list[Path]]:
    """Start small groups of workers concurrently, then dispatch on completion."""
    context = multiprocessing.get_context("fork")
    families, outputs = [], []
    entries = []
    slots = {}
    accepted = 0

    def tasks() -> Iterator[PackingTask]:
        for index, group in enumerate(groups):
            output = Path(scratch) / f"packed-{index:06d}.arrow"
            outputs.append(output)
            yield group, output

    ordered = tasks()
    try:
        for start in range(0, worker_count, _PACKING_FAMILY_SIZE):
            for task in islice(ordered, min(worker_count - start, _PACKING_FAMILY_SIZE)):
                parent, child = context.Pipe()
                entries.append((parent, child, task))
                if isinstance(task[0], (SharedText, SharedTextSpans)):
                    slots[parent] = task[0].slot
            if start == len(entries):
                break
            owned = range(start, len(entries))
            process = context.Process(
                target=_start_packing_family,
                args=(entries, owned, encoder, storage, shared_text, eos_token_id, max_length),
            )
            process.start()
            families.append(process)
            for index in owned:
                entries[index][1].close()
        active = {parent for parent, _, _ in entries}
        for next_task in chain(ordered, repeat(None, len(active))):
            pipe = wait_connections(active)[0]
            try:
                rows, error = pipe.recv()
            except EOFError:
                raise RuntimeError("Parquet packing worker exited before completing its group") from None
            if error is not None:
                raise RuntimeError(f"Parquet packing worker failed:\n{error}")
            accepted += rows
            if pipe in slots:
                assert release is not None
                release.send(slots.pop(pipe))
            pipe.send(next_task)
            if next_task is None:
                active.remove(pipe)
            elif isinstance(next_task[0], (SharedText, SharedTextSpans)):
                slots[pipe] = next_task[0].slot
        if isinstance(encoder, QwenRawTextEncoder):
            encoder.finish_stock_requests()
        if on_outputs_ready is not None and outputs:
            # Every worker result was acknowledged after its Arrow writer
            # closed. Read the ordered shards while the family exits.
            on_outputs_ready(outputs)
    except BaseException:
        for process in families:
            _stop_packing_family(process)
        raise
    finally:
        for parent, child, _ in entries:
            parent.close()
            child.close()
        for process in families:
            process.join()
            process.close()
    return accepted, outputs


def _materialize_tokenized_shards(outputs: list[Path]) -> Dataset:
    return Dataset(concat_tables([MemoryMappedTable.from_file(str(path)) for path in outputs]))


def _packed_groups(encoded):
    """Bridge physical page boundaries without copying any token buffers."""
    parts = []
    count = 0
    for offsets, values in encoded:
        first = 0
        rows = len(offsets) - 1
        while first < rows:
            stop = min(rows, first + PACK_BATCH_ROWS - count)
            parts.append((offsets, values, first, stop))
            count += stop - first
            first = stop
            if count == PACK_BATCH_ROWS:
                yield parts
                parts = []
                count = 0
    if parts:
        yield parts


def _write_packed_pages(pool, encode, pages, workers, capacity, scratch):
    """Overlap bounded input, ordered BFD groups and contiguous Arrow shards."""
    def ordered():
        # Expensive pages can strand workers in the final group. Start
        # larger pages first within one wave, with a second wave queued.
        # Consume only the original page order so BFD ties are unchanged.
        def weight(i):
            frame = pages[i]
            dictionary = frame.dictionary
            return frame.page.uncompressed + (
                dictionary.uncompressed if dictionary is not None and frame.page.encoding != 0 else 0
            )

        pending = {}
        for begin in range(0, len(pages), workers):
            end = min(begin + workers, len(pages))
            if not begin:
                for i in sorted(range(end), key=weight, reverse=True):
                    pending[i] = pool.submit(encode, i)
            following = range(end, min(end + workers, len(pages)))
            for i in sorted(following, key=weight, reverse=True):
                pending[i] = pool.submit(encode, i)
            for i in range(begin, end):
                _, result = pending.pop(i).result()
                yield result

    # Let Arrow serialize the exact list item names and nullability.
    # Each writer gathers immutable source slices in the original BFD
    # order directly into the stream, avoiding an ID-sized staging array.
    direct = hasattr(ArrowTokenizer, "write_packed_shard") and np.little_endian
    if direct:
        column = pa.list_(pa.int32())
        schema = pa.schema([("input_ids", column), ("seq_lengths", column)]).serialize().to_pybytes()

    def write(path, groups):
        if direct:
            return ArrowTokenizer.write_packed_shard(path, schema, groups, capacity)
        count = 0
        with ExitStack() as stack:
            writer = None
            for pieces in groups:
                values, lengths, offsets, bins = ArrowTokenizer.pack_pages(pieces, capacity)
                packed = _packed_table(values.view(np.int32), lengths, offsets, bins)
                if writer is None:
                    writer = stack.enter_context(pa.ipc.new_stream(str(path), packed.schema))
                writer.write_table(packed)
                count += len(lengths)
        return count

    def materialize(path, batch):
        # Mapping only after the stream has closed lets readers validate
        # the EOS marker and keeps all work inside the preparation timer.
        count = write(path, batch)
        return count, MemoryMappedTable.from_file(str(path))

    # One map per shard, ordered by submission even if writers finish
    # out of order. Limit the outstanding groups as well as the read-ahead.
    outputs = []
    accepted = 0
    lanes = min(4, max(1, workers // 3))
    with ThreadPoolExecutor(max_workers=lanes) as writers:
        groups = _packed_groups(ordered())
        pending = deque()
        while batch := list(islice(groups, 8)):
            path = Path(scratch) / f"fused-{len(outputs) + len(pending):06d}.arrow"
            pending.append(writers.submit(materialize, path, batch))
            if len(pending) >= lanes + 1:
                count, table = pending.popleft().result()
                outputs.append(table)
                accepted += count
        for task in pending:
            count, table = task.result()
            outputs.append(table)
            accepted += count
    if not accepted:
        raise ValueError("Every example in the 'train' split was dropped during tokenization.")
    report_rejected_rows(sum(p.page.rows for p in pages), accepted, "streaming tokenization of 'train' (raw text)")
    logger.info("Fused %d accepted documents into %d BFD shards", accepted, len(outputs))
    return Dataset(concat_tables(outputs))


def fuse_packed(parquet, config, asset, scratch):
    if ArrowTokenizer is None or not hasattr(ArrowTokenizer, "pack_pages"):
        return None
    workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    return _tokenize_fused_pages(
        parquet, config.text_field, None, asset, workers, capacity=config.max_length, scratch=scratch
    )


def _tokenize_fused_pages(parquet, text_field, dataset, asset, workers, *, capacity=None, scratch=None):
    """Decode and emit complete PLAIN rows in worker-local Snappy windows."""
    guard = qwen_span_hazard_bitmap()
    plan = parquet_text_pages(parquet, text_field, workers)
    if plan is None or guard is None:
        return None
    pages = list(plan)
    if not pages or workers < 2:
        return None
    state = threading.local()
    mask_lock = threading.Lock()
    ones = b""

    def make_table(offsets, ids):
        nonlocal ones
        if len(ids) > len(ones):
            with mask_lock:
                if len(ids) > len(ones):
                    ones = b"\x01" * (1 << (len(ids) - 1).bit_length())
        tokens = pa.ListArray.from_arrays(offsets, pa.array(ids.view(np.int32)))
        values = pa.Array.from_buffers(pa.int8(), len(ids), [None, pa.py_buffer(ones).slice(0, len(ids))])
        mask = pa.ListArray.from_arrays(tokens.offsets, values)
        return pa.table({"input_ids": tokens, "attention_mask": mask})

    with start_qwen_split_tokenizers(asset, defer_native=True) as (encoder, metadata):
        rules = encoder.native_stock_rules
        if rules is None:
            return None
        eos = metadata.eos_token_id

        def encode(index):
            frame = pages[index]
            page = frame.page
            compressed = None
            nullable = frame.nullable
            view = memoryview(frame.mapped).cast("B")
            if page.encoding == 0:
                header, payload = _read_struct(view, page.offset)
                if header[1] == 0 and (not frame.nullable or header[5][3] == 3) and header[2] <= 32 << 20:
                    # A detached Rust call may only borrow immutable input.
                    compressed = frame.mapped.slice(payload, page.end - payload).to_pybytes()
            elif identity_dictionary(view, frame.dictionary, page, nullable):
                header, payload = _read_struct(view, frame.dictionary.offset)
                if header[2] <= 32 << 20:
                    compressed = frame.mapped.slice(payload, frame.dictionary.end - payload).to_pybytes()
                    nullable = False
            decoded = frame.decode_with_arrow() if compressed is None else None
            if not hasattr(state, "native"):
                model.result()
                state.native = encoder.arrow_encoder.copy_worker()
            if compressed is not None:
                args = (compressed, page.rows, nullable, header[2], rules, eos, guard)
                result = state.native.encode_fused(*args) if capacity is None else state.native.encode_fused(*args, capacity)
                if result is not None:
                    return index, make_table(*result) if capacity is None else result
                decoded = frame.decode_with_arrow()
            if not hasattr(state, "fallback"):
                fallback = QwenRawTextEncoder(None)
                fallback.arrow_encoder = state.native
                fallback.use_stock_pretokenizer(QwenPretokenizerFallback(fallback, asset[2]["added_tokens_decoder"]))
                state.fallback = fallback
            if capacity is not None:
                values = encode_bfd_documents(decoded.to_pylist(), state.fallback, eos, capacity)
                return index, (values.offsets.to_numpy(), values.values.to_numpy().view(np.uint32))
            return index, encode_arrow_documents(decoded.combine_chunks(), state.fallback, eos, None)

        # Start dictionary pages first so Arrow can overlap model construction.
        # Only completed tables enter output, in physical page order.
        order = sorted(
            range(len(pages)),
            key=lambda i: (pages[i].page.encoding == 0, -pages[i].page.uncompressed),
        )
        tables = [None] * len(pages)
        with ThreadPoolExecutor(max_workers=2) as startup, ThreadPoolExecutor(max_workers=workers) as pool:
            model = startup.submit(encoder.prepare)
            if capacity is not None:
                return _write_packed_pages(pool, encode, pages, workers, capacity, scratch), metadata
            fingerprint = startup.submit(getattr, dataset, "_fingerprint")
            for index, table in pool.map(encode, order):
                tables[index] = table
            key = Hasher.hash((fingerprint.result(), "qwen3-fused-pages-v1", text_field, eos))
    return Dataset(pa.concat_tables(tables), fingerprint=key, split=dataset.split)


def tokenize_arrow_text(
    dataset: Dataset, encoder: QwenRawTextEncoder | DeferredQwenTokenizer, config: PreprocessingConfig
) -> Dataset | None:
    """Map physical Arrow rows into untruncated token lists in the offline bake's scratch scope."""
    scratch = scratch_map_directory()
    workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    if (
        scratch is None
        or workers <= 1
        or not config.pack_sequences
        or not config.append_eos
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or dataset.format["columns"] != dataset.column_names
        or config.text_field not in dataset.column_names
        or not len(dataset)
        or threading.current_thread() is not threading.main_thread()
        or "fork" not in multiprocessing.get_all_start_methods()
        or multiprocessing.get_start_method(allow_none=True) not in (None, "fork")
    ):
        return None
    source = dataset.data
    if source.schema.field(config.text_field).type not in (pa.string(), pa.large_string()):
        return None
    workers = min(workers, (len(dataset) + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS)
    result: Dataset | None = None

    def materialize_before_join(outputs: list[Path]) -> None:
        nonlocal result
        result = _materialize_tokenized_shards(outputs)

    with ExitStack() as stack:
        staged = None
        if type(encoder) is DeferredQwenTokenizer:
            if encoder._asset is None:
                return None
            if isinstance(source, _FlatTextTable) and source._source is not None:
                parquet = stack.enter_context(closing(MappedTextParquet(source._source)))
                stage_spans = ArrowTokenizer is not None and hasattr(ArrowTokenizer, "encode_arrow_spans")
                include_hazards = (
                    stage_spans
                    and hasattr(ArrowTokenizer, "encode_stock_fragments")
                    and os.environ.get("HALO_QWEN_NATIVE_STOCK_FRAGMENTS", "1") == "1"
                )
                if include_hazards and hasattr(ArrowTokenizer, "encode_fused"):
                    fused = _tokenize_fused_pages(parquet, config.text_field, dataset, encoder._asset, workers)
                    if fused is not None:
                        return fused
                staging = tempfile.mkdtemp(prefix="tokenized-", dir=scratch)
                staged = stack.enter_context(
                    stage_parquet_inputs(
                        parquet, config, staging, share_plain_pages=stage_spans, include_hazards=include_hazards
                    )
                )
            encoder, metadata = stack.enter_context(start_qwen_split_tokenizers(encoder._asset, defer_native=True))
            eos_id = metadata.eos_token_id
        else:
            eos_id = encoder.hf_tokenizer.eos_token_id
            if eos_id is None:
                return None
        if staged is not None:
            encoder.prepare_for_fork()
            workers = min(workers, MAX_TEXT_SLOTS - 1)
            _pack_staged_groups(
                staged.groups,
                encoder,
                eos_id,
                None,
                staging,
                workers,
                storage=staged.storage,
                release=staged.release,
                on_outputs_ready=materialize_before_join,
            )
            return result
        else:
            if isinstance(source, _FlatTextTable) and source._source is not None:
                source.install(source._decode(config.text_field, encoder.prepare_for_fork))
            encoder.prepare_for_fork()
            text = source.column(config.text_field)
            groups = (
                (start, min(PACK_BATCH_ROWS, len(text) - start)) for start in range(0, len(text), PACK_BATCH_ROWS)
            )
            staging = tempfile.mkdtemp(prefix="tokenized-", dir=scratch)
            _, outputs = _pack_staged_groups(groups, encoder, eos_id, None, staging, workers, shared_text=text)
    return _materialize_tokenized_shards(outputs)


def stream_packed_text(
    parquet: pq.ParquetFile,
    encoder: QwenRawTextEncoder,
    config: PreprocessingConfig,
    eos_token_id: int,
    scratch: str,
    *,
    staged_inputs: StagedTextInputs | None = None,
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
        logger.info("Parquet reader process feeds ordered Arrow groups to packing workers in shared buffers")
        accepted, outputs = _pack_staged_groups(
            staged_inputs.groups,
            encoder,
            eos_token_id,
            config.max_length,
            scratch,
            workers,
            storage=staged_inputs.storage,
            release=staged_inputs.release,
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
