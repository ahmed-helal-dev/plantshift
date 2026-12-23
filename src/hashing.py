"""Perceptual hashing (near-duplicate search) and freezing the test sets with SHA-256."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from src.common import SPLITS, on_disk, read_csv

FROZEN_JSON = SPLITS / "FROZEN.json"
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # bits set per byte


def phash_file(path) -> str:
    """64-bit perceptual hash as 16 hex digits; '' if the file cannot be read."""
    try:
        with Image.open(path) as im:
            return str(imagehash.phash(im.convert("RGB")))
    except Exception:
        return ""


def to_uint64(hex_hashes) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_hashes], dtype=np.uint64)


def hamming(h, hashes: np.ndarray) -> np.ndarray:
    """Number of differing bits between one hash and every hash in an array."""
    x = np.bitwise_xor(hashes, np.uint64(h))
    return POP8[x.view(np.uint8)].reshape(-1, 8).sum(1)


class UnionFind:
    """Merges items into groups: union(a, b) puts a and b (and their groups) together."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[int]]:
        out = defaultdict(list)
        for i in range(len(self.parent)):
            out[self.find(i)].append(i)
        return list(out.values())


def link_near_duplicates(uf: UnionFind, hashes: np.ndarray, members: list[int], thresh: int,
                         known=None):
    """Union every pair of members whose hashes differ in <= thresh bits.
    known[i] = True: the leaf of image i is in the leaf map. Two known images are never
    linked by hash, because the leaf map already says whether they show the same leaf."""
    for a in range(len(members)):
        close = np.nonzero(hamming(hashes[a], hashes[a + 1:]) <= thresh)[0]
        for b in close:
            j = a + 1 + int(b)
            if known is None or not (known[a] and known[j]):
                uf.union(members[a], members[j])


def list_sha256(paths) -> str:
    """SHA-256 of the sorted relative paths joined by newlines (the course's method)."""
    return hashlib.sha256("\n".join(sorted(paths)).encode("utf-8")).hexdigest()


def content_sha256(paths, root) -> str:
    """SHA-256 over the SHA-256 of every file's bytes: proves no image was changed."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(hashlib.sha256(on_disk(Path(root) / p).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def verify_frozen(root=None) -> dict:
    """Recompute every frozen hash and stop with an error if anything changed."""
    frozen = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    for fname, info in frozen.items():
        raw = (SPLITS / fname).read_bytes()
        listed = raw.decode("utf-8").split("\n")
        if hashlib.sha256(raw).hexdigest() != info["list_sha256"]:
            raise SystemExit(f"FROZEN TEST SET CHANGED: {fname} no longer matches its hash")
        in_csv = sorted(r["path"] for r in read_csv(SPLITS / info["csv"]))
        if in_csv != sorted(listed):
            raise SystemExit(f"{info['csv']} does not match the frozen list {fname}")
        if root is not None and content_sha256(listed, root) != info["content_sha256"]:
            raise SystemExit(f"FROZEN TEST SET CHANGED: an image file in {fname} was modified")
    return frozen


def check_before_test(splits) -> None:
    """Call before scoring: a test split may only be used if it is still the frozen one."""
    if any(s in ("pd_test", "pd_rest", "pv_labtest") for s in splits):
        verify_frozen()
        print("Test split: report this number, do NOT change anything because of it.")
