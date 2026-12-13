"""Keep stock fallback tokenization independent of the native encoder's startup."""

import hashlib
import multiprocessing
import os
import re
import secrets
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from threading import BoundedSemaphore

from transformers import Qwen2Tokenizer

from halo.data.preprocessed.qwen_pretokenizer import QwenPretokenizerFallback
from halo.hardware import available_cpu_count
from halo.model_loading._canonical_bpe import verified, _SOURCE
from halo.model_loading._native_arrow.backend import ArrowTokenizer
from halo.model_loading.qwen_unicode_guard import QWEN3_ADDED_TOKEN_PREFIX
from halo.model_loading.tokenizer_backend import (
    QwenRawTextEncoder,
    _VerifiedQwenAsset,
    load_local_qwen_raw_text_encoder,
    load_local_qwen_stock_backend,
)

_QWEN_ADDED_TOKENS = re.compile(rb'("added_tokens":)\s*\[.*?\](?=\s*,\s*"normalizer":)', re.DOTALL)


@dataclass(frozen=True, slots=True)
class _StockMetadata:
    eos_token_id: int
    vocab_size: int

    def __len__(self) -> int:
        return self.vocab_size


def _stock_metadata(asset: tuple[Path, bytes, dict]) -> _StockMetadata:
    # The hash-verified Qwen files have a dense base vocabulary followed by
    # consecutive added IDs. These two fields do not require the BPE tables.
    config = asset[2]
    added_tokens = config["added_tokens_decoder"]
    eos_id = next(int(index) for index, token in added_tokens.items() if token["content"] == config["eos_token"])
    return _StockMetadata(eos_id, max(map(int, added_tokens)) + 1)


def _unwrap_tokenizer(tokenizer):
    return tokenizer


class DeferredQwenTokenizer:
    """Hold audited files until the offline map can build native and HF tables together.

    Non-map uses, including access to mutable tokenizer state, permanently switch to
    the ordinary HF object. No process or background thread is owned by this proxy.
    """

    def __init__(self, asset: tuple[Path, bytes, dict]):
        object.__setattr__(self, "_asset", asset)
        object.__setattr__(self, "_wrapped", None)

    def materialize(self):
        if self._wrapped is None:
            wrapped = load_local_qwen_raw_text_encoder(*self._asset).hf_tokenizer
            object.__setattr__(self, "_wrapped", wrapped)
            object.__setattr__(self, "_asset", None)
        return self._wrapped

    @property
    def __class__(self):
        return Qwen2Tokenizer

    def __getattr__(self, name):
        if name in ("_asset", "_wrapped"):
            raise AttributeError(name)
        if self._asset is not None:
            if name in ("eos_token", "pad_token"):
                return self._asset[2][name]
            if name == "eos_token_id":
                return _stock_metadata(self._asset).eos_token_id
        return getattr(self.materialize(), name)

    def __setattr__(self, name, value):
        setattr(self.materialize(), name, value)

    def __len__(self):
        return len(_stock_metadata(self._asset)) if self._asset is not None else len(self._wrapped)

    def __call__(self, *args, **kwargs):
        return self.materialize()(*args, **kwargs)

    def __reduce__(self):
        return _unwrap_tokenizer, (self.materialize(),)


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
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with listener, ready:
        try:
            _, source_json, config = asset
            backend = load_local_qwen_stock_backend(source_json)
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


def _encoder_factory(asset):
    # Read and verify the graph before page threads start. This avoids
    # making the native constructor wait for Python I/O during large copies.
    source = asset[1]
    if isinstance(source, bytes) and hasattr(ArrowTokenizer, "_from_rank_edges") and (
        type(asset) is _VerifiedQwenAsset or verified(source, _SOURCE)
    ):
        index = Path(__file__).resolve().parents[2] / "model_loading" / "_canonical_bpe" / "edges.bin"
        try:
            edges = index.read_bytes()
        except OSError:
            edges = None
        if edges and hashlib.sha256(edges).hexdigest() == "8169dd694b589682241f42c7e1737d50b4c0b903a1fbbafe0c46b4789ffe4558":
            def create(current):
                if current is source:
                    return ArrowTokenizer._from_rank_edges(edges)
                return ArrowTokenizer(current, audited_reachable=True, parallel=True)

            return create
    return partial(ArrowTokenizer, audited_reachable=True, parallel=True)


@contextmanager
def start_qwen_split_tokenizers(
    asset: tuple[Path, bytes, dict],
    *,
    defer_native: bool = False,
) -> Iterator[tuple[QwenRawTextEncoder, _StockMetadata]]:
    """Build the exact HF and native tokenizers concurrently on Linux."""
    metadata = _stock_metadata(asset)
    if ArrowTokenizer is not None:
        encoder = QwenRawTextEncoder(None, asset[1])
        encoder.defer_arrow_encoder(_encoder_factory(asset))
        encoder.use_stock_pretokenizer(QwenPretokenizerFallback(encoder, asset[2]["added_tokens_decoder"]))
        if not defer_native:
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
        added_tokens = asset[2]["added_tokens_decoder"]
        # The input guards send possible added-token markers to the stock
        # backend. The native encoder can skip scanning for those tokens again.
        native_json = asset[1]
        can_skip_markers = all(re.match(QWEN3_ADDED_TOKEN_PREFIX, token["content"]) for token in added_tokens.values())
        if can_skip_markers:
            native_json = _QWEN_ADDED_TOKENS.sub(rb"\1 []", native_json, count=1)
        encoder = QwenRawTextEncoder(None, native_json, stock_encode=fallback, stock_finish=fallback.finish)
        if not defer_native:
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
