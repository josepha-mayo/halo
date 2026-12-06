import json

import pytest
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def test_native_nemotron_applies_explicit_merge_ranks(tmp_path):
    native = pytest.importorskip("halo.model_loading._nemotron_native._halo_gigatoken")
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ab"], vocab["bc"] = 256, 257
    stock = Tokenizer(models.BPE(vocab, [("b", "c"), ("a", "b")], ignore_merges=True))
    stock.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    stock.add_special_tokens(["[e]", "[e]x", "<EOF>"])
    model_asset = tmp_path / "tokenizer.json"
    stock.save(str(model_asset), pretty=True)
    assert json.loads(model_asset.read_bytes())["model"]["ignore_merges"]
    encoder = native.NemotronTokenizer(model_asset.read_bytes())

    texts = ["abc", "[e]x abc<EOF>", "abc café\r\n２", "[e] abc ABCd", "a" * 66048]
    assert stock.encode(texts[0], add_special_tokens=False).ids == [vocab["a"], vocab["bc"]]
    eos = stock.token_to_id("<EOF>")
    for cap in (None, 0, 4):
        offsets, values = encoder.encode_batch(texts, cap, eos)
        expected = [entry.ids[:cap] + [eos] for entry in stock.encode_batch(texts, add_special_tokens=False)]
        assert [values[start:end].tolist() for start, end in zip(offsets[:-1], offsets[1:], strict=True)] == expected
