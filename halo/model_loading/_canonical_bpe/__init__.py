"""Check the pinned tokenizer in parallel before constructing the native rank graph."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SOURCE = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
_SIZE = 17077484
_BLOCK = 1 << 20
_DIGESTS = (
    "ff1b16d06043bd9c85186c1e0544b288911cabaeb9b46bae88c2075913c02ea1",
    "4a631b9d6c61723dc1979e73f99409facf59fc89ea7ca9094c5baf75175e67f5",
    "8d7a5ba4140273489539b1cbb7077055258c7caa58b5f6ded0953b16523b4af9",
    "f3791e39762eb775ee9739871744625fe2f978f2bcb316aaf43cb5816cbc698f",
    "6e3ca91686878d0e5d78293661899876d90e7c32239da339b1a2e9b130fbd324",
    "53400b8c2ecab77f5c6afa52bdbd9faa149bb6e8437a5f29581ab7ccb5dcadee",
    "ea146c14d7d27dde85c044c31631a18c6cc049c5d94fe7b5b4be4e11fd432b32",
    "7f7e583b400d92b743fbb2f0efa9ec595d15fa3c56ced2e344b7c6d2bd005b0d",
    "7cd204a3f56ee5df9e689cf13176d24de312ae985816bca9ef0569cb93f2532b",
    "d2c37e8ab832cad8cac5673fee06cd5c5b8c5b35e4bbb5aa750447464a8c2016",
    "715a014ffa29e123e2cfa38f4810c6b11dd967eed9b384a9334dbc27c50fb742",
    "c3389d1d354f851fb4ecca1724c6aefa439253503e18ec9593839272dccca6a3",
    "d74ad94503dd6025861c0933b316d5a19b2cf7136f0fd224b3f78e24d05e5de9",
    "7558e51836c1d2dbe78f55bf34912fdb9b4840cf72910cbe7ae0b477c91dbe27",
    "db2aa54aa1d8093d97c49b897c97328538e9040060ddddfad06c4f033fed6eb4",
    "2d5280355355bd345b0a553a07529da6fa0bde0bf9f55741d5bd92f3740ffce8",
    "27bfbe8c1f792388ad731c85112ecbc171394b5bca24dd25d9d6e9555a6136ef",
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


def model_index():
    data = Path(__file__).with_name("model.idx").read_bytes()
    if hashlib.sha256(data).hexdigest() != "6e16c457407d1afd74575a65b8d466860cde7e61dcd4fb314c6edda89fba4348":
        raise ValueError("Invalid model index")
    return data
