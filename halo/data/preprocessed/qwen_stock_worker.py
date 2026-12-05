"""Keep stock fallback tokenization independent of the native encoder's startup."""

import gc
import multiprocessing
import os
import secrets
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path

from halo.model_loading.tokenizer_backend import QwenRawTextEncoder, load_local_qwen_raw_text_encoder


@dataclass(frozen=True, slots=True)
class _StockMetadata:
    eos_token_id: int
    vocab_size: int

    def __len__(self) -> int:
        return self.vocab_size


def _answer(conn: Connection, tokenizer, texts: list[str]) -> None:
    with conn:
        try:
            values = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
            conn.send((True, [value.ids for value in values]))
        except Exception as exc:
            conn.send((False, str(exc)))


def _serve(listener: Listener, ready: Connection, asset: tuple[Path, str, dict]) -> None:
    # Only objects created by this short-lived worker need cyclic collection.
    gc.freeze()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with listener, ready:
        try:
            tokenizer = load_local_qwen_raw_text_encoder(*asset).hf_tokenizer
            backend = tokenizer.backend_tokenizer
            backend.no_padding()
            backend.no_truncation()
            ready.send((True, _StockMetadata(tokenizer.eos_token_id, len(tokenizer))))
        except Exception as exc:
            ready.send((False, str(exc)))
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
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
                pool.submit(_answer, conn, backend, texts)


@dataclass(frozen=True, slots=True)
class _Fallback:
    address: str
    key: bytes

    def __call__(self, texts: list[str]) -> list[list[int]]:
        with Client(self.address, family="AF_UNIX", authkey=self.key) as conn:
            conn.send(texts)
            if not conn.poll(30):
                raise RuntimeError("The Qwen stock tokenizer worker did not respond.")
            ok, result = conn.recv()
        if not ok:
            raise RuntimeError(f"The Qwen stock tokenizer worker failed: {result}")
        return result


@contextmanager
def start_qwen_split_tokenizers(asset: tuple[Path, str, dict]) -> Iterator[tuple[QwenRawTextEncoder, _StockMetadata]]:
    """Build the exact HF and native tokenizers concurrently on Linux."""
    context = multiprocessing.get_context("fork")
    fallback = _Fallback("\0halo-qwen-" + secrets.token_hex(12), secrets.token_bytes(32))
    with Listener(fallback.address, family="AF_UNIX", backlog=32, authkey=fallback.key) as listener:
        receive, send = context.Pipe(duplex=False)
        process = context.Process(target=_serve, args=(listener, send, asset), daemon=True)
        process.start()
    send.close()
    try:
        encoder = QwenRawTextEncoder(None, asset[1], stock_encode=fallback)
        encoder.prepare_for_fork()
        if not receive.poll(30):
            raise RuntimeError("The Qwen stock tokenizer worker did not start.")
        ok, result = receive.recv()
        if not ok:
            raise RuntimeError(f"The Qwen stock tokenizer worker failed to start: {result}")
        yield encoder, result
    finally:
        receive.close()
        if process.is_alive():
            with suppress(OSError, EOFError), Client(fallback.address, family="AF_UNIX", authkey=fallback.key) as conn:
                conn.send(None)
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
