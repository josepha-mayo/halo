"""Raw-text bake equivalence at the offline preparation entry point."""

from types import SimpleNamespace

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend


@pytest.mark.parametrize("pack_sequences,append_eos", [(False, False), (False, True), (True, True)])
def test_text_bake_preserves_document_order_and_eos(pack_sequences, append_eos, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    dataset = Dataset.from_dict({"body": ["a b b a", None, " ", "", "b a"], "labels": [9, 8, 7, 6, 5]}).select(
        [4, 1, 0, 3, 2]
    )
    config = PreprocessingConfig(
        model_name_or_path="unused",
        mode="text",
        text_field="body",
        max_length=3,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=2,
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    if pack_sequences:
        expected = [[3, 2, 1], [2, 3, 3, 2, 1], [1]]
    elif append_eos:
        expected = [[3, 2, 1], [2, 3, 1], [1]]
    else:
        expected = [[3, 2], [2, 3, 3]]
    assert tokenized[:] == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}


def test_qwen_bulk_encoder_preserves_order_and_routes_unsafe_documents(monkeypatch):
    bulk_batches, stock_batches, initialized = [], [], []

    def document_ids(texts):
        return [[ord(character) for character in text] for text in texts]

    def bulk_encode(texts, *, parallel):
        assert not parallel
        bulk_batches.append(texts)
        return document_ids(texts)

    def create_bulk_encoder(backend):
        initialized.append(backend)
        return SimpleNamespace(encode_batch_list=bulk_encode)

    class StockTokenizer:
        backend_tokenizer = object()

        def __call__(self, texts, *, add_special_tokens, truncation, return_attention_mask):
            assert not (add_special_tokens or truncation or return_attention_mask)
            stock_batches.append(texts)
            return {"input_ids": document_ids(texts)}

    stock = StockTokenizer()
    monkeypatch.setattr(tokenizer_backend, "gigatoken", SimpleNamespace(Tokenizer=create_bulk_encoder))
    encoder = tokenizer_backend.QwenRawTextEncoder(stock)
    mixed = ["Crème — €", "<|im_start|>literal", "plain raw text", "\U000330f6\U000f5460\ud05c", "e\u0301"]
    assert encoder(mixed) == document_ids(mixed)
    assert encoder(["U+2000: \u2000", "U+2001: \u2001"]) == document_ids(["U+2000: \u2000", "U+2001: \u2001"])
    assert encoder(["another raw document"]) == document_ids(["another raw document"])
    assert bulk_batches == [[mixed[0], mixed[2]], ["another raw document"]]
    assert stock_batches == [[mixed[1], mixed[3], mixed[4]], ["U+2000: \u2000", "U+2001: \u2001"]]
    assert initialized == [stock.backend_tokenizer]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
