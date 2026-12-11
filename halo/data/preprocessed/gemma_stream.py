"""Decode and tokenize flat local Parquet text in one ordered worker pool."""

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from heapq import heappop, heappush
from threading import Condition

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import Hasher

from halo.data.preprocessed.gemma_tokenizer import TOKENIZER_SHA256, GemmaTokenizer, unpack_plain_pages
from halo.data.preprocessed.parquet_page_batches import (
    MappedTextParquet,
    decode_text_frame,
    independent_text_pages,
)
from halo.data.preprocessed.parquet_text_source import ParquetTextTable
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)


class _UnsupportedGemmaAsset(Exception):
    pass


def _decode_and_encode_frames(frames, workers, decode, encode, prepared):
    """Decode up to two waves while the model loads, then drain in parallel."""
    ordered = sorted(
        enumerate(frames),
        key=lambda item: sum(page.uncompressed for page in item[1]),
        reverse=True,
    )
    jobs = iter(enumerate(ordered))
    pending = []
    results = [None] * len(frames)
    condition = Condition()
    # Reservations include both in-flight and buffered decoded frames.
    startup_limit = workers * 2
    startup_reserved = 0
    exhausted = False
    aborted = False

    def wake(_):
        with condition:
            condition.notify_all()

    def stop():
        nonlocal aborted
        with condition:
            aborted = True
            condition.notify_all()

    def has_work():
        return aborted or prepared.done() or (not exhausted and startup_reserved < startup_limit)

    prepared.add_done_callback(wake)

    def run():
        nonlocal startup_reserved, exhausted
        model = None
        native = None
        try:
            while True:
                with condition:
                    condition.wait_for(has_work)
                    if aborted:
                        return
                    ready = prepared.done()
                    if ready and pending:
                        _, ordinal, decoded = heappop(pending)
                        job = None
                    else:
                        job = next(jobs, None)
                        if job is None:
                            if ready:
                                return
                            exhausted = True
                            continue
                        if not ready:
                            startup_reserved += 1

                if ready and model is None:
                    model = prepared.result()
                    if model is None:
                        raise _UnsupportedGemmaAsset

                if job is not None:
                    priority, (ordinal, frame) = job
                    decoded = decode(frame)
                    if not ready:
                        with condition:
                            if aborted:
                                return
                            if not prepared.done():
                                heappush(pending, (priority, ordinal, decoded))
                                continue
                        model = prepared.result()
                        if model is None:
                            raise _UnsupportedGemmaAsset

                if native is None:
                    native = model.copy_worker()
                results[ordinal] = encode(decoded, native)
        except BaseException:
            stop()
            raise
        finally:
            if native is not None:
                native.release_worker()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            running = [pool.submit(run) for _ in range(workers)]
            for thread in running:
                thread.result()
        except BaseException:
            stop()
            raise
    return results


def tokenize_gemma_parquet(
    dataset: Dataset,
    prepare_tokenizer,
    text_field: str,
    cap: int | None,
    eos_id: int | None,
    workers: int,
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
        or not hasattr(GemmaTokenizer, "encode_arrow")
    ):
        return None

    with MappedTextParquet(source.source) as parquet:
        plan = independent_text_pages(parquet, text_field, workers)
        if plan is None:
            return None
        view, column, nullable, dictionary, frames = plan
        page_data = pa.py_buffer(view)
        decode = partial(
            decode_text_frame,
            source=page_data,
            column=column,
            nullable=nullable,
            dictionary=dictionary,
        )
        worker_count = min(workers, len(frames))

        def is_plain(frame):
            return unpack_plain_pages is not None and all(
                page.encoding == 0 and (not nullable or page.definition_rle) for page in frame
            )

        logger.info(
            "Streaming %d Parquet frames through %d Gemma workers, with %d direct Snappy frames",
            len(frames),
            worker_count,
            sum(is_plain(frame) for frame in frames),
        )

        def decode_frame(frame):
            plain = None
            if is_plain(frame):
                start = frame[0].payload
                ranges = [(page.payload - start, page.end - start, page.rows, page.expanded) for page in frame]
                try:
                    plain = unpack_plain_pages(
                        page_data.slice(start, frame[-1].end - start).to_pybytes(),
                        ranges,
                        nullable,
                    )
                except ValueError:
                    logger.debug(
                        "Direct decode declined a Parquet frame, using Arrow",
                        exc_info=True,
                    )
            if plain is not None:
                return plain, None
            return None, decode(frame)

        def encode(decoded, native):
            plain, text = decoded
            if plain is not None:
                offsets, ids = native.encode_plain(plain, cap, eos_id)
            else:
                if text.null_count:
                    text = pc.drop_null(text)
                _, positions, values = text.buffers()
                bounds = np.frombuffer(
                    positions,
                    dtype=np.int32,
                    count=len(text) + 1,
                    offset=4 * text.offset,
                )
                start, stop = int(bounds[0]), int(bounds[-1])
                relative = bounds - start if start else bounds
                data = values.slice(start, stop - start).to_pybytes() if stop > start else b""
                offsets, ids = native.encode_arrow(data, relative.tolist(), cap, eos_id)
            tokens = pa.ListArray.from_arrays(offsets, pa.array(ids.view(np.int32)))
            mask = pa.ListArray.from_arrays(tokens.offsets, pa.array(np.ones(len(tokens.values), dtype=np.int8)))
            return pa.table({"input_ids": tokens, "attention_mask": mask})

        try:
            with ThreadPoolExecutor(max_workers=2) as startup:
                prepared = startup.submit(prepare_tokenizer)
                fingerprint = startup.submit(getattr, dataset, "_fingerprint")
                tables = _decode_and_encode_frames(frames, worker_count, decode_frame, encode, prepared)
                source_fingerprint = fingerprint.result()
        except _UnsupportedGemmaAsset:
            return None
    key = Hasher.hash(
        (
            source_fingerprint,
            TOKENIZER_SHA256,
            "gemma-native-parquet",
            text_field,
            cap,
            eos_id,
        )
    )
    return Dataset(pa.concat_tables(tables), fingerprint=key, split=dataset.split)
