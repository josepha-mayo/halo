"""Derive the byte permutation and two parent IDs per merge from Qwen JSON."""
import hashlib
import json
import struct
import sys
from pathlib import Path


def compile_edges(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4":
        raise ValueError("Unexpected tokenizer asset")
    model = json.loads(source)["model"]
    vocab = model["vocab"]
    visible = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
    hidden = [b for b in range(256) if b not in visible]
    alphabet = dict(zip(visible + list(range(256, 256 + len(hidden))), visible + hidden, strict=True))
    first = sorted((vocab[chr(ch)], byte) for ch, byte in alphabet.items())
    if [i for i, _ in first] != list(range(256)) or len(vocab) != 256 + len(model["merges"]):
        raise ValueError("Invalid byte alphabet or merge count")
    output = bytearray(b for _, b in first)
    for i, (left, right) in enumerate(model["merges"], 256):
        a, b = vocab[left], vocab[right]
        if min(a, b) < 0 or max(a, b) >= i or vocab[left + right] != i:
            raise ValueError(f"Invalid merge at {i}")
        output.extend(struct.pack("<II", a, b))
    return bytes(output)


if __name__ == "__main__":
    data = compile_edges(Path(sys.argv[1]))
    Path(sys.argv[2]).write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), len(data))
