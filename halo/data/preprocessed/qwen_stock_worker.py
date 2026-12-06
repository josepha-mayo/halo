"""Keep stock fallback tokenization independent of the native encoder's startup."""

import multiprocessing
import os
import re
import secrets
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from threading import BoundedSemaphore

from halo.data.preprocessed.qwen_pretokenizer import QwenPretokenizerFallback
from halo.hardware import available_cpu_count
from halo.model_loading._native_arrow.backend import ArrowTokenizer
from halo.model_loading.qwen_rank_loader import load_qwen_ranks
from halo.model_loading.qwen_unicode_guard import QWEN3_ADDED_TOKEN_PREFIX
from halo.model_loading.tokenizer_backend import QwenRawTextEncoder, load_local_qwen_stock_backend


@dataclass(frozen=True, slots=True)
class _StockMetadata:
    eos_token_id: int
    vocab_size: int

    def __len__(self) -> int:
        return self.vocab_size


def _answer(conn: Connection, tokenizer, texts: list[str], limit: BoundedSemaphore) -> None:
    with conn, suppress(EOFError, BrokenPipeError, ConnectionResetError):
        while True:
            try:
                with limit:
                    values = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
                    result = [value.ids for value in values]
            except Exception as exc:
                conn.send((False, str(exc)))
                return
            conn.send((True, result))
            texts = conn.recv()


def _serve(listener: Listener, ready: Connection, asset: tuple[Path, bytes, dict]) -> None:
    # The backend lives for the entire lifetime of this isolated child. Leave
    # its large vocabulary to process teardown after all requests have joined.
    global _stock_backend
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with listener, ready:
        try:
            _, source_json, config = asset
            _stock_backend = backend = load_local_qwen_stock_backend(source_json)
            backend.no_padding()
            backend.no_truncation()
            eos_id = backend.token_to_id(config["eos_token"])
            if eos_id is None:
                raise ValueError("The audited Qwen fallback tokenizer lacks its EOS token.")
            ready.send((True, _StockMetadata(eos_id, backend.get_vocab_size(with_added_tokens=True))))
        except Exception as exc:
            ready.send((False, str(exc)))
            return
        limit = BoundedSemaphore(4)
        with ThreadPoolExecutor(max_workers=available_cpu_count()) as pool:
            while True:
                conn = listener.accept()
                try:
                    texts = conn.recv()
                except EOFError:
                    conn.close()
                    continue
                if texts is None:
                    conn.close()
                    return
                pool.submit(_answer, conn, backend, texts, limit)


@dataclass(slots=True)
class _Fallback:
    address: str
    key: bytes
    connection: Connection | None = None
    stopping: bool = False

    def __call__(self, texts: list[str]) -> list[list[int]]:
        if self.connection is None:
            self.connection = Client(self.address, family="AF_UNIX", authkey=self.key)
        conn = self.connection
        try:
            conn.send(texts)
            if not conn.poll(30):
                raise RuntimeError("The Qwen stock tokenizer worker did not respond.")
            ok, result = conn.recv()
            if not ok:
                raise RuntimeError(f"The Qwen stock tokenizer worker failed: {result}")
        except BaseException:
            conn.close()
            self.connection = None
            raise
        return result

    def finish(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        with suppress(OSError, EOFError), Client(self.address, family="AF_UNIX", authkey=self.key) as conn:
            conn.send(None)


@contextmanager
def start_qwen_split_tokenizers(
    asset: tuple[Path, bytes, dict],
) -> Iterator[tuple[QwenRawTextEncoder, _StockMetadata]]:
    """Build the exact HF and native tokenizers concurrently on Linux."""
    # The hash-verified Qwen files have a dense base vocabulary followed by
    # consecutive added IDs. These two fields do not require the BPE tables.
    config = asset[2]
    added_tokens = config["added_tokens_decoder"]
    eos_id = next(int(index) for index, token in added_tokens.items() if token["content"] == config["eos_token"])
    metadata = _StockMetadata(eos_id, max(map(int, added_tokens)) + 1)
    if ArrowTokenizer is not None:
        encoder = QwenRawTextEncoder(None, asset[1])
        encoder.prepare_from_arrow(ArrowTokenizer(asset[1], audited_reachable=True, parallel=True))
        encoder.use_stock_pretokenizer(QwenPretokenizerFallback(encoder, added_tokens))
        encoder.prepare_for_fork()
        yield encoder, metadata
        return
    context = multiprocessing.get_context("fork")
    fallback = _Fallback("\0halo-qwen-" + secrets.token_hex(12), secrets.token_bytes(32))
    with Listener(fallback.address, family="AF_UNIX", backlog=32, authkey=fallback.key) as listener:
        receive, send = context.Pipe(duplex=False)
        process = context.Process(target=_serve, args=(listener, send, asset), daemon=True)
        process.start()
    send.close()
    try:
        encoder = QwenRawTextEncoder(None, asset[1], stock_encode=fallback, stock_finish=fallback.finish)
        if all(re.match(QWEN3_ADDED_TOKEN_PREFIX, token["content"]) for token in added_tokens.values()):
            encoder.prepare_from_ranks(load_qwen_ranks(asset[1]))
        encoder.prepare_for_fork()
        yield encoder, metadata
        if not receive.poll(30):
            raise RuntimeError("The Qwen stock tokenizer worker did not start.")
        ok, result = receive.recv()
        if not ok:
            raise RuntimeError(f"The Qwen stock tokenizer worker failed to start: {result}")
        if result != metadata:
            raise RuntimeError("The Qwen stock tokenizer metadata differs from the audited assets.")
    finally:
        receive.close()
        if process.is_alive():
            fallback.finish()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
