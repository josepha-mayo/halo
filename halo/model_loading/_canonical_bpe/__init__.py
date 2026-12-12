"""Check the pinned tokenizer in parallel before constructing the native rank graph."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SOURCE = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
_SIZE = 11422654
_BLOCK = 1 << 20
_DIGESTS = (
    "8886df3d75ac19579c3223d76ac63dcc8b1a40acffb7e4f1e8a0bd0496930174",
    "b8311440e5fe7241d136f6a3594535d18035fa789528702d9c63085c12258800",
    "68911c7dd354ed67ca0802d4d7c4c6c905c294de0f4a19c69dcd85b9b897e2bc",
    "dd3c666fbe319fa82f24d2f71db4801b93e6797b311c5fdc2004a540c1c2d9ad",
    "1a932b719e7d68a980bc421f3c820bf8c43c09a586748ceaec21b030ced6ee56",
    "733df29acbc0031150edc5c6f609a8f741a669b3f1c302c603057e305b0bf2f7",
    "250970b09804067ae465989c4f05bec86d68dd349a23fded1a6f4257808d10f3",
    "25a282608fc1bd985f21f4a60e566c29adcee17cff977ba91f7cb499b09caae4",
    "c4ed845189c8bc914ec5f02cd4518f63e481d2aebfcf8ffce507fc36e3ce3df7",
    "6d0200b05ccf0c88c9a9c22e0189b4a103ed37ea08662799fc0615a2374125f3",
    "36be1aff1c4fa7f0765895145658bd803e355800093e427cda1cc0df2696c87f",
)


def verified(source: bytes, expected: str) -> bool:
    """Verify ordered chunks of the same immutable bytes that the native loader will use."""
    if expected != _SOURCE or not hasattr(os, "sched_getaffinity"):
        return hashlib.sha256(source).hexdigest() == expected
    if len(source) != _SIZE or len(_DIGESTS) != (_SIZE + _BLOCK - 1) // _BLOCK:
        return False
    workers = min(len(os.sched_getaffinity(0)), len(_DIGESTS), 8)
    if workers <= 1:
        return hashlib.sha256(source).hexdigest() == expected
    view = memoryview(source)

    def match(i):
        start = i * _BLOCK
        return hashlib.sha256(view[start : start + _BLOCK]).hexdigest() == _DIGESTS[i]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return all(pool.map(match, range(len(_DIGESTS))))
