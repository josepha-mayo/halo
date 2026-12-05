"""Raw-text bake equivalence at the offline preparation entry point."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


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
