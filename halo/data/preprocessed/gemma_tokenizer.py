"""Defer the exact Gemma 4 tokenizer until its text path needs it."""

from hashlib import sha256
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer

from halo.data.preprocessed.metadata import PreprocessingConfig

try:
    from halo.model_loading._gemma_native._halo_gigatoken import GemmaTokenizer, unpack_plain_pages
except ImportError:
    GemmaTokenizer = None
    unpack_plain_pages = None

_ASSETS = {
    "config.json": "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}
TOKENIZER_SHA256 = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"


class DeferredGemmaTokenizer:
    """Only the audited Gemma raw-text preparation path uses the lightweight view."""

    eos_token = "<eos>"
    eos_token_id = 1
    pad_token = "<pad>"
    pad_token_id = 0

    def __init__(self, folder: Path):
        self.name_or_path = str(folder)
        self._loaded = None

    def prepare_native(self):
        # Keep the read and content check inside the timed prepare call.
        # The frame workers can decode while this checks the 32 MB asset.
        try:
            payload = (Path(self.name_or_path) / "tokenizer.json").read_bytes()
        except OSError:
            return None
        if sha256(payload).hexdigest() != TOKENIZER_SHA256:
            return None
        return GemmaTokenizer(payload)

    def materialize(self):
        if self._loaded is None:
            self._loaded = AutoTokenizer.from_pretrained(self.name_or_path, trust_remote_code=False)
        return self._loaded

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.materialize(), name)

    def __len__(self):
        return 262144 if self._loaded is None else len(self._loaded)


def defer_gemma_tokenizer(config: PreprocessingConfig) -> DeferredGemmaTokenizer | None:
    if (
        GemmaTokenizer is None
        or (transformers.__version__, tokenizers.__version__) != ("5.24.1", "0.23.1")
        or config.mode != "text"
        or config.is_vlm
        or config.tokenizer_backend != "hf"
        or config.trust_remote_code
        or any((config.pad_token, config.eos_token, config.bos_token, config.chat_template))
    ):
        return None
    folder = Path(config.model_name_or_path)
    if not (folder / "tokenizer.json").is_file() or (folder / "added_tokens.json").exists():
        return None
    try:
        for name, expected in _ASSETS.items():
            payload = (folder / name).read_bytes()
            if sha256(payload).hexdigest() != expected:
                return None
    except OSError:
        return None
    return DeferredGemmaTokenizer(folder)
