"""Apply stock Qwen NFC, added-token and pretokenizer rules before shared BPE."""

import re
from weakref import ref

from tokenizers import Regex, normalizers, pre_tokenizers
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX

try:
    from halo.model_loading._native_arrow._halo_gigatoken import StockRules
except (ImportError, OSError):
    StockRules = None


class QwenPretokenizerFallback:
    """Use the stock HF normalizer and split grammar without a second vocabulary."""

    def __init__(self, encoder, tokens: dict) -> None:
        self._encoder = ref(encoder)
        self.normalizer = normalizers.NFC()
        self.split = pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False)
        self.ids = {token["content"]: int(index) for index, token in tokens.items()}
        if not self.ids or any(
            not token["content"] or token["normalized"] or token["single_word"] or token["lstrip"] or token["rstrip"]
            for token in tokens.values()
        ):
            raise ValueError("Unsupported added-token rules in audited Qwen config.")
        # At a shared position Hugging Face uses the longest added token.
        # All audited entries are literal, without whitespace or word-boundary flags.
        self.rules = None if StockRules is None else StockRules(PRETOKENIZE_REGEX, list(self.ids.items()))
        self.added = re.compile("|".join(re.escape(s) for s in sorted(self.ids, key=len, reverse=True)))

    def _segment(self, text: str) -> list[int]:
        if not text:
            return []
        normalized = self.normalizer.normalize_str(text)
        pieces = [piece.encode("utf-8") for piece, _ in self.split.pre_tokenize_str(normalized)]
        encoder = self._encoder()
        assert encoder is not None
        return encoder.encode_stock_pieces(pieces)

    def _encode(self, text: str) -> list[int]:
        ids = []
        start = 0
        for match in self.added.finditer(text):
            ids.extend(self._segment(text[start : match.start()]))
            ids.append(self.ids[match[0]])
            start = match.end()
        ids.extend(self._segment(text[start:]))
        return ids

    def __call__(self, texts: list[str]) -> list[list[int]]:
        encoder = self._encoder()
        if self.rules is not None and encoder is not None and encoder.arrow_encoder is not None:
            return [encoder.arrow_encoder.encode_exact_stock(text, self.rules) for text in texts]
        return [self._encode(text) for text in texts]
