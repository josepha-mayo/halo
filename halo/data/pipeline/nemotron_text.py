"""Batch the audited Nemotron fast tokenizer and construct typed Arrow columns."""

from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

_NEMOTRON_TOKENIZER_SHA256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"


def is_nemotron_lightning_tokenizer(tokenizer: PreTrainedTokenizer) -> bool:
    """Identify the public tokenizer by its local model asset."""
    if not tokenizer.is_fast or not tokenizer.name_or_path:
        return False
    path = Path(tokenizer.name_or_path) / "tokenizer.json"
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == _NEMOTRON_TOKENIZER_SHA256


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

    tokens = pa.array(valid, type=pa.list_(pa.int32()))
    ones = pa.array(np.ones(len(tokens.values), dtype=np.int8))
    mask = pa.ListArray.from_arrays(tokens.offsets, ones)
    return pa.table({"input_ids": tokens, "attention_mask": mask})
