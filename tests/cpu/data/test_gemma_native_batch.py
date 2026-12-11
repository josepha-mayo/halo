"""Gemma's prefetched cache probes preserve the Hugging Face token stream."""

import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import Replace
from tokenizers.pre_tokenizers import Split

from halo.model_loading._gemma_native._halo_gigatoken import GemmaTokenizer

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("aligned_front", [False, True])
@pytest.mark.parametrize("cut_masks", [False, True])
@pytest.mark.parametrize("fused_ascii", [False, True])
@pytest.mark.parametrize(("cap", "eos"), [(None, None), (14, 1), (0, 1)])
def test_batched_probes_preserve_collisions_and_literal_tokens(cap, eos, aligned_front, cut_masks, fused_ascii):
    pieces = ["<unk>", "<eos>", "<act>", "▁", "a", "b", ">", "<", "/", "é", "▁a", "ab", "▁ab", ">▁", ">▁<", ">▁</"]
    pieces.extend(f"<0x{byte:02X}>" for byte in range(256))
    tokenizer = Tokenizer(
        BPE(
            vocab={piece: index for index, piece in enumerate(pieces)},
            merges=[("▁", "a"), ("a", "b"), ("▁a", "b"), (">", "▁"), (">▁", "<"), (">▁<", "/")],
            byte_fallback=True,
            fuse_unk=True,
            unk_token="<unk>",
        )
    )
    tokenizer.normalizer = Replace(" ", "▁")
    tokenizer.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    tokenizer.add_special_tokens([AddedToken("<act>", normalized=False, special=True)])
    native = GemmaTokenizer(
        tokenizer.to_str(pretty=True).encode(), aligned_front=aligned_front,
        cut_masks=cut_masks, fused_ascii=fused_ascii,
    ).copy_worker()
    assert native.probe_batch_enabled()
    assert native.aligned_front_enabled() == aligned_front
    assert native.cut_masks_enabled() == cut_masks
    assert native.fused_ascii_enabled() == fused_ascii

    # The two space-prefixed words hash to the same short-cache slot.
    words = ("antinuuk", "rqbhrlvj")
    rows = [
        "a " + " ".join(words[index % 2] for index in range(count))
        for count in (63, 64, 65, 129)
    ]
    rows += ["> </x é<act>ab ▁汉🙂\x00 " + rows[-1] + "<act>>▁</", " " * 48, "é"]
    rows += [" ab aba ababab aab bba > </", " ab " + "ab" * 7 + " " + "ab" * 8]
    rows.extend("a" * offset + "▁ ▁ > </ é🙂, b" for offset in (29, 30, 31, 32, 61, 62, 63, 64))
    encoded = [row.encode() for row in rows]
    bounds = [0]
    for row in encoded:
        bounds.append(bounds[-1] + len(row))
    offsets, ids = native.encode_arrow(b"".join(encoded), bounds, cap, eos)

    actual = [ids[start:end].tolist() for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
    expected = [encoding.ids[:cap] + ([] if eos is None else [eos]) for encoding in tokenizer.encode_batch(rows)]
    assert actual == expected


def test_worker_reset_rebuilds_exact_cache_for_long_and_displaced_keys():
    symbols = ["<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz", "é", "🙂", "▁a"]
    symbols.extend(f"<0x{byte:02X}>" for byte in range(256))
    tokenizer = Tokenizer(
        BPE(
            vocab={piece: i for i, piece in enumerate(symbols)},
            merges=[("▁", "a")],
            byte_fallback=True,
            fuse_unk=True,
            unk_token="<unk>",
        )
    )
    tokenizer.normalizer = Replace(" ", "▁")
    tokenizer.pre_tokenizer = Split(" ", behavior="merged_with_previous")
    source = tokenizer.to_str(pretty=True).encode()
    worker = GemmaTokenizer(source).copy_worker()
    rows = [
        " antinuuk rqbhrlvj" * 131,
        "é🙂🙂 漢語 " + "a" * 1023,
        " antinuuk rqbhrlvj" * 32 + " é🙂🙂 " + "a" * 1023,
    ]
    for _ in range(2):
        for text in rows:
            raw = text.encode()
            offsets, ids = worker.encode_arrow(raw, [0, len(raw)])
            assert offsets.tolist() == [0, len(ids)]
            assert ids.tolist() == tokenizer.encode(text).ids
        worker.release_worker()
