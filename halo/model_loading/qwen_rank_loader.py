"""Build BPE ranks directly from a hash-verified Qwen3 tokenizer at startup."""

import json
import multiprocessing
from binascii import b2a_base64
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from halo.hardware import available_cpu_count


def _vocabulary_part(data: bytes) -> bytes:
    # Invert the GPT byte-to-Unicode alphabet. JSON decoding handles escaped
    # quotes and backslashes before the mapping back to source bytes.
    direct = {*range(33, 127), *range(161, 173), *range(174, 256)}
    remap = dict(enumerate((i for i in range(256) if i not in direct), 256))
    vocab = json.loads(b"{" + data + b"}")
    return b"".join(
        b2a_base64(word.translate(remap).encode("latin1"), newline=False) + b" %d\n" % index
        for word, index in vocab.items()
    )


def load_qwen_ranks(source: bytes):
    """Rebuild the native vocabulary and merges without parsing the redundant merge strings.

    Only used on the audited file. All 256 single bytes come first and
    merge i produces token 256+i. The rank reader checks dense ordered IDs.
    Added tokens and normalization-sensitive text bypass this encoder.
    """
    from gigatoken import Tokenizer  # noqa: PLC0415
    from gigatoken.gigatoken_rs import BPETokenizer  # noqa: PLC0415

    first = source.index(b'"vocab": {') + len(b'"vocab": {')
    last = source.index(b"\n    },", first)
    workers = min(6, max(1, available_cpu_count() // 2))
    # The pinned JSON has one entry per line and never includes a literal
    # newline inside a string. Split only at whole entry boundaries.
    cuts = [first] + [source.index(b",\n", first + i * (last - first) // workers) + 1 for i in range(1, workers)]
    parts = [source[start:end].removesuffix(b",") for start, end in zip(cuts, [*cuts[1:], last], strict=True)]
    with TemporaryDirectory(prefix="halo-qwen-ranks-") as scratch:
        ranks = Path(scratch) / "tokenizer.model"
        config = Path(scratch) / "tokenizer_config.json"
        config.write_bytes(b"{}")
        with (
            ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool,
            ranks.open("wb") as stream,
        ):
            stream.writelines(pool.map(_vocabulary_part, parts))
        return Tokenizer(BPETokenizer.from_tiktoken_model(ranks, config, "qwen2"))
