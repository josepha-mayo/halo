"""Defer the HF tokenizer for offline raw text from the audited Nemotron checkpoint.

The preparation loader may return this proxy before its ordinary HF load. The
native text path may skip the serialized-backend check while the proxy is still
deferred. Fallback paths can materialize it explicitly or call it normally.
"""

from hashlib import file_digest
from pathlib import Path
from threading import Lock

import tokenizers
import transformers
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from halo.data.pipeline.nemotron_text import NemotronTokenizer, is_nemotron_lightning_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig

_AUDITED_CONFIGS = {
    "config.json": "a3827a0f5e311547b40943dc081e3ff2f8a277466e8c1a3df2291e8db8a7617c",
    "special_tokens_map.json": "e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b",
    "tokenizer_config.json": "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc",
}

_AUDITED_METADATA = {
    "is_fast": True,
    "eos_token": "<|im_end|>",
    "pad_token": "<|im_end|>",
    "eos_token_id": 11,
    "pad_token_id": 11,
}


def _loaded_tokenizer(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    return tokenizer


class DeferredNemotronTokenizer:
    """Expose the audited raw-text metadata until a caller needs the HF object."""

    def __init__(self, model_path: str):
        object.__setattr__(self, "_model_path", model_path)
        object.__setattr__(self, "_wrapped", None)
        object.__setattr__(self, "_load_lock", Lock())

    @property
    def is_deferred(self) -> bool:
        return self._wrapped is None

    def materialize(self) -> PreTrainedTokenizerBase:
        if self._wrapped is None:
            with self._load_lock:
                if self._wrapped is None:
                    tokenizer = AutoTokenizer.from_pretrained(self._model_path, trust_remote_code=False)
                    object.__setattr__(self, "_wrapped", tokenizer)
        return self._wrapped

    @property
    def __class__(self):
        return type(self.materialize())

    def __getattr__(self, name):
        if name in {"_model_path", "_wrapped", "_load_lock"}:
            raise AttributeError(name)
        if self.is_deferred:
            if name == "name_or_path":
                return self._model_path
            if name in _AUDITED_METADATA:
                return _AUDITED_METADATA[name]
        return getattr(self.materialize(), name)

    def __setattr__(self, name, value):
        setattr(self.materialize(), name, value)

    def __delattr__(self, name):
        delattr(self.materialize(), name)

    def __len__(self):
        return 131072 if self.is_deferred else len(self._wrapped)

    def __call__(self, *args, **kwargs):
        return self.materialize()(*args, **kwargs)

    def __reduce__(self):
        return _loaded_tokenizer, (self.materialize(),)


def defer_nemotron_tokenizer(config: PreprocessingConfig) -> DeferredNemotronTokenizer | None:
    """Return a lazy tokenizer only for the checkpoint and software we audited."""
    if (
        NemotronTokenizer is None
        or (transformers.__version__, tokenizers.__version__) != ("5.24.1", "0.23.1")
        or config.mode != "text"
        or config.is_vlm
        or config.tokenizer_backend != "hf"
        or config.trust_remote_code
        or any((config.pad_token, config.eos_token, config.bos_token, config.chat_template))
    ):
        return None

    folder = Path(config.model_name_or_path)
    if not folder.is_dir() or (folder / "added_tokens.json").exists():
        return None

    tokenizer = DeferredNemotronTokenizer(str(config.model_name_or_path))
    try:
        for filename, expected in _AUDITED_CONFIGS.items():
            with (folder / filename).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != expected:
                    return None
        # Reuse the verified tokenizer.json payload when the native encoder starts.
        if not is_nemotron_lightning_tokenizer(tokenizer):
            return None
    except OSError:
        return None
    return tokenizer
