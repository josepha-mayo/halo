"""Defer the HF tokenizer for offline raw text from the audited GPT-OSS checkpoint.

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

from halo.data.preprocessed.gptoss_direct import is_gptoss_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig

_AUDITED_CONFIGS = {
    "config.json": "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce",
    "special_tokens_map.json": "dd5e191d20c12d2fee1da5bae14ca1db0f5f4215300af691f23cdee97120a293",
    "tokenizer_config.json": "9279e942392b742d633c7adbb89ebe002c98399db8926a7af5125c726f404070",
}

_AUDITED_METADATA = {
    "is_fast": True,
    "eos_token": "<|return|>",
    "pad_token": "<|endoftext|>",
    "eos_token_id": 200002,
    "pad_token_id": 199999,
}


def _loaded_tokenizer(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    return tokenizer


class DeferredGptOssTokenizer:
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
        return 200019 if self.is_deferred else len(self._wrapped)

    def __call__(self, *args, **kwargs):
        return self.materialize()(*args, **kwargs)

    def __reduce__(self):
        return _loaded_tokenizer, (self.materialize(),)


def defer_gptoss_tokenizer(config: PreprocessingConfig) -> DeferredGptOssTokenizer | None:
    """Return a lazy tokenizer only for the checkpoint and software we audited."""
    if (
        not (config.pack_sequences and config.packing_strategy == "bfd" and config.append_eos and 1 <= config.max_length <= 4096)
        or (transformers.__version__, tokenizers.__version__) != ("5.26.0", "0.23.3")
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

    tokenizer = DeferredGptOssTokenizer(str(config.model_name_or_path))
    try:
        for filename, expected in _AUDITED_CONFIGS.items():
            with (folder / filename).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != expected:
                    return None
        # Reuse the verified tokenizer.json payload when the native encoder starts.
        if not is_gptoss_tokenizer(tokenizer):
            return None
    except OSError:
        return None
    return tokenizer
