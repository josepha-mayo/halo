"""Batch the audited Nemotron fast tokenizer and construct typed Arrow columns."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.model_loading._canonical_bpe import model_index, verified

try:
    from halo.model_loading._nemotron_native._halo_gigatoken import NemotronTokenizer, unpack_plain_pages
except ImportError:  # Unsupported platforms keep the existing encoder.
    NemotronTokenizer = None
    unpack_plain_pages = None

AUDITED_NEMOTRON_TOKENIZER_SHA256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
_NEMOTRON_BACKEND_SHA256 = "09cb931bc995f3c3241983c8f224d7a0ba02a985f529216f32ebc1866f8d6ae1"


def is_nemotron_lightning_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """Identify the public tokenizer by its local model asset."""
    if not tokenizer.is_fast or not tokenizer.name_or_path:
        return False
    path = Path(tokenizer.name_or_path) / "tokenizer.json"
    if not path.is_file():
        return False
    return _audited_payload(str(path), _asset_identity(path)) is not None


def _asset_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _audited_payload(path: str, identity: tuple[int, int, int, int]) -> bytes | None:
    source = Path(path).read_bytes()
    return source if verified(source, AUDITED_NEMOTRON_TOKENIZER_SHA256) else None


def supports_native_nemotron(tokenizer: PreTrainedTokenizer) -> bool:
    """Allow the byte-for-byte audited fast backend, including its live rules."""
    if NemotronTokenizer is None:
        return False
    backend = tokenizer.backend_tokenizer.to_str().encode()
    return sha256(backend).hexdigest() == _NEMOTRON_BACKEND_SHA256


def native_nemotron_encoder(path: str, expected_bytes: int | None = None):
    if NemotronTokenizer is None:
        return None
    return _native_encoder(path, _asset_identity(Path(path)), expected_bytes)


@lru_cache(maxsize=1)
def _native_encoder(path: str, identity: tuple[int, int, int, int], expected_bytes: int | None):
    source = _audited_payload(path, identity)
    return NemotronTokenizer(source, expected_bytes, model_index=model_index()) if source is not None else None


def tokenize_native_nemotron_batch(
    rows: dict[str, list[Any]],
    *,
    tokenizer_path: str,
    text_field: str,
    eos_id: int | None,
    cap: int | None,
) -> pa.Table:
    texts = [text for text in rows.get(text_field, ()) if isinstance(text, str) and text]
    encoder = native_nemotron_encoder(tokenizer_path)
    if encoder is None:
        raise RuntimeError("The native Nemotron tokenizer is unavailable")
    offsets, ids = encoder.encode_batch(texts, cap, eos_id)
    return nemotron_token_table(pa.ListArray.from_arrays(offsets, pa.array(ids.view(np.int32))))


def nemotron_token_table(tokens: pa.ListArray) -> pa.Table:
    ones = pa.array(np.ones(len(tokens.values), dtype=np.int8))
    mask = pa.ListArray.from_arrays(tokens.offsets, ones)
    return pa.table({"input_ids": tokens, "attention_mask": mask})


def tokenize_nemotron_batch(
    rows: dict[str, list[Any]],
    *,
    tokenizer: PreTrainedTokenizer,
    text_field: str,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> pa.Table:
    """Return the same valid rows as the ordinary text map followed by its filter."""
    texts = [text for text in rows.get(text_field, ()) if isinstance(text, str) and text]
    encoded = ()
    if texts:
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)[
            "input_ids"
        ]
    eos_id = tokenizer.eos_token_id if append_eos else None
    cap = max_length - int(eos_id is not None)
    valid = []
    for ids in encoded:
        if truncate and len(ids) > cap:
            ids = ids[:cap]
        if eos_id is not None:
            ids.append(eos_id)
        if ids:
            valid.append(ids)

    return nemotron_token_table(pa.array(valid, type=pa.list_(pa.int32())))
