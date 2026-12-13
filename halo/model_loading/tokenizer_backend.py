"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import tokenizers
import transformers
from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers
from transformers import AddedToken, Qwen2Tokenizer
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX

from halo.model_loading._canonical_bpe import verified

if TYPE_CHECKING:
    import numpy as np
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4

# Serialized fast tokenizer of Qwen3-4B-Instruct-2507 at cdbee75f. Eligibility is a tokenizer property,
# independent of the corpus and of the path the tokenizer was loaded from.
_QWEN3_BULK_BACKEND_SHA256 = "41e00eccf531cffc2e562d38bdd879d41e5044ea279af5b73c6a32aabcc8fe04"
_QWEN3_TOKENIZER_FILES = {
    "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
}
# This audited alphabet is NFC as a whole: no combining marks or canonical composition pairs.
# U+2000 and U+2001 normalize to other spaces. '<' is the added-token prefix.
QWEN3_FALLBACK_CHARS = re.compile(r"[^\x00-\x3b\x3d-\xff\u2002-\u206f\u20a0-\u20cf]")


def encode_raw_text_batch(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """Encode unpadded, untruncated documents without model-added tokens."""
    return tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]


class QwenRawTextEncoder:
    """Accelerate audited Qwen document batches and retain HF semantics for other inputs."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer | None,
        backend_json: str | bytes | None = None,
        stock_encode: Callable[[list[str]], list[list[int]]] | None = None,
        stock_finish: Callable[[], None] | None = None,
    ):
        self._tokenizer = tokenizer
        self._backend_json = backend_json
        self._stock_encode = stock_encode
        self._stock_finish = stock_finish
        self._encoder = None
        self.arrow_encoder = None
        self._arrow_factory = None
        self._serial_documents = False

    def __reduce__(self):
        return type(self), (self._tokenizer,)

    @property
    def hf_tokenizer(self) -> PreTrainedTokenizer:
        assert self._tokenizer is not None
        return self._tokenizer

    @property
    def cache_key(self) -> tuple[str, str, str]:
        """Identity of the native path and its audited document guard."""
        return "gigatoken-qwen3-nfc", version("gigatoken"), QWEN3_FALLBACK_CHARS.pattern

    @staticmethod
    def partition(texts: list[str]) -> tuple[list[int], list[int]]:
        """Return bulk and stock document positions in input order."""
        bulk, stock = [], []
        for index, text in enumerate(texts):
            safe = "<" not in text if text.isascii() else QWEN3_FALLBACK_CHARS.search(text) is None
            (bulk if safe else stock).append(index)
        return bulk, stock

    def prepare(self) -> None:
        """Build the native model without starting encoder threads or filling the worker cache."""
        if self._encoder is None and self.arrow_encoder is None:
            if self._arrow_factory is not None:
                self.arrow_encoder = self._arrow_factory(self._backend_json)
                self._backend_json = None
            elif self._backend_json is None:
                self._encoder = gigatoken.Tokenizer(self._tokenizer.backend_tokenizer)
            else:
                self._encoder = gigatoken.Tokenizer.from_json(self._backend_json)
                self._backend_json = None

    def defer_arrow_encoder(self, factory) -> None:
        """Build the audited Arrow backend when Parquet decoding begins."""
        self._arrow_factory = factory

    def prepare_for_fork(self) -> None:
        """Prepare the model, using its existing vocabulary cache in each forked worker."""
        self.prepare()
        self._serial_documents = True

    def finish_stock_requests(self) -> None:
        """Let the stock tokenizer start shutting down once all batches have completed."""
        if self._stock_finish is not None:
            self._stock_finish()

    def encode_bulk_documents(self, texts: Iterable[str | bytes]) -> list[np.ndarray]:
        """Encode each audited document using the native prototype's vocabulary cache."""
        self.prepare()
        if self.arrow_encoder is not None:
            return [self.arrow_encoder.encode(text.encode() if isinstance(text, str) else text) for text in texts]
        return [self._encoder.encode(text) for text in texts]

    def encode_bulk_flat(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return native document offsets and contiguous IDs for eligible text."""
        self.prepare()
        if self._serial_documents or self.arrow_encoder is not None:
            import numpy as np  # noqa: PLC0415

            rows = self.encode_bulk_documents(texts)
            offsets = np.zeros(len(rows) + 1, dtype=np.int64)
            np.cumsum([len(row) for row in rows], out=offsets[1:])
            return offsets, np.concatenate(rows) if rows else np.empty(0, dtype=np.uint32)
        layout = self._encoder.encode_batch(texts, parallel=False).layout
        return layout.offsets.data, layout.content.data

    def use_stock_pretokenizer(self, fallback: Callable[[list[str]], list[list[int]]]) -> None:
        """Share this encoder's merge tables with the stock pretokenizer."""
        self._stock_encode = fallback

    @property
    def native_stock_rules(self):
        return getattr(self._stock_encode, "rules", None)

    def encode_stock_pieces(self, pieces: list[bytes]) -> list[int]:
        self.prepare()
        assert self.arrow_encoder is not None
        return self.arrow_encoder.encode_pieces(pieces).tolist()

    def encode_stock(self, texts: list[str]) -> list[list[int]]:
        """Encode fallback documents with the stock tokenizer."""
        if self._stock_encode is not None:
            return self._stock_encode(texts)
        if self._serial_documents:
            backend = self.hf_tokenizer.backend_tokenizer
            if backend.padding is None and backend.truncation is None:
                return [item.ids for item in backend.encode_batch_fast(texts, add_special_tokens=False)]
        return encode_raw_text_batch(self.hf_tokenizer, texts)

    def __call__(self, texts: list[str]) -> list[list[int]]:
        """Select the backend per document and restore the original order."""
        bulk, stock = self.partition(texts)
        if not bulk:
            return self.encode_stock(texts)
        self.prepare()
        if self.arrow_encoder is not None:
            encoded = [[] for _ in texts]
            for index, ids in zip(bulk, self.encode_bulk_documents(texts[i] for i in bulk), strict=True):
                encoded[index] = ids.tolist()
            for index, ids in zip(stock, self.encode_stock([texts[i] for i in stock]), strict=True):
                encoded[index] = ids
            return encoded
        if not stock:
            return self._encoder.encode_batch_list(texts, parallel=False)

        encoded = [[] for _ in texts]
        fast = self._encoder.encode_batch_list([texts[i] for i in bulk], parallel=False)
        for index, ids in zip(bulk, fast, strict=True):
            encoded[index] = ids
        for index, ids in zip(stock, self.encode_stock([texts[i] for i in stock]), strict=True):
            encoded[index] = ids
        return encoded


def _qwen_raw_text_runtime_supported() -> bool:
    return (
        gigatoken is not None
        and version("gigatoken") == "0.9.0"
        and tokenizers.__version__ == "0.23.1"
        and transformers.__version__ == "5.24.1"
    )


class _VerifiedQwenAsset(tuple):
    """An immutable binding between the verified source and the loader.

    Only the validated file reader creates this type. On serialization,
    revert to a plain tuple so another process always revalidates it.
    """

    __slots__ = ()

    def __reduce__(self):
        return tuple, (tuple(self),)


def read_local_qwen_tokenizer_files(model_path: str) -> tuple[Path, bytes, dict[str, Any]] | None:
    """Read the audited local JSON assets, including the tokenizer configuration."""
    root = Path(model_path)
    if not root.is_dir() or not _qwen_raw_text_runtime_supported():
        return None
    try:
        # Optional HF sidecars can change added tokens or the chat template.
        if any(
            (root / name).exists()
            for name in ("special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_templates")
        ):
            return None
        files = {}
        for name, digest in _QWEN3_TOKENIZER_FILES.items():
            data = (root / name).read_bytes()
            if not verified(data, digest):
                return None
            files[name] = data
    except OSError:
        return None
    return _VerifiedQwenAsset((root, files["tokenizer.json"], json.loads(files["tokenizer_config.json"])))


def _configure_qwen_backend(backend: Tokenizer) -> None:
    # Match Qwen2Tokenizer's reconstructed ByteLevel settings, including its offsets and decoder.
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()


def load_local_qwen_stock_backend(source_json: bytes) -> Tokenizer:
    """Build the stock raw encoder directly from the audited tokenizer JSON."""
    backend = Tokenizer.from_buffer(source_json)
    _configure_qwen_backend(backend)
    return backend


def load_local_qwen_raw_text_encoder(
    root: Path, source_json: bytes, tokenizer_config: dict[str, Any]
) -> QwenRawTextEncoder:
    """Load the pinned wrapper directly, preserving its stock backend and raw-token semantics."""
    kwargs = tokenizer_config.copy()
    kwargs["added_tokens_decoder"] = {
        int(key): AddedToken(**value) for key, value in kwargs["added_tokens_decoder"].items()
    }
    kwargs["extra_special_tokens"] = kwargs.pop("additional_special_tokens")
    kwargs.pop("tokenizer_class")
    kwargs.pop("add_bos_token")
    tokenizer = Qwen2Tokenizer(tokenizer_file=str(root / "tokenizer.json"), name_or_path=str(root), **kwargs)
    _configure_qwen_backend(tokenizer.backend_tokenizer)
    # The verified source JSON differs from the reconstructed backend only in these ByteLevel flags.
    # Gigatoken returns token IDs. It ignores offsets and does no decoding on this path.
    return QwenRawTextEncoder(tokenizer, source_json)


def resolve_qwen_raw_text_encoder(tokenizer: PreTrainedTokenizer) -> QwenRawTextEncoder | None:
    """Return a worker-local encoder for the audited tokenizer and native library versions."""
    if not _qwen_raw_text_runtime_supported():
        return None
    if type(tokenizer) is not Qwen2Tokenizer or tokenizer.split_special_tokens:
        return None
    backend_json = tokenizer.backend_tokenizer.to_str()
    signature = hashlib.sha256(backend_json.encode()).hexdigest()
    return QwenRawTextEncoder(tokenizer, backend_json) if signature == _QWEN3_BULK_BACKEND_SHA256 else None


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
