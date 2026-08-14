"""Word list -> symbol chains at a chosen alphabet size.

A word is padded to `max_bytes` and read as a bit string, then regrouped into
symbols of `bits_per_symbol`. This makes alphabet size and chain depth two knobs
on one dial: 80 bits = 80 binary symbols = 40 dibits = 20 nibbles = 10 bytes.

Depth vs width is the central open question of the project (see PLAN).
"""
from pathlib import Path

import torch

__all__ = ["load_words", "encode", "split", "split_indices", "legal_dims"]


def load_words(path, max_bytes: int = 10):
    """Newline-delimited word list, filtered to words that fit in `max_bytes`.

    The run reported in README used a 685,789-entry German list of which 287,487
    fit in 10 bytes. Provenance of that exact file was not recorded -- see
    README, DATA. Any comparable list should reproduce the qualitative findings;
    absolute bits/word will shift.
    """
    words = [w.strip() for w in Path(path).read_text(encoding="utf-8").splitlines()]
    return [w for w in words if w and len(w.encode("utf-8")) <= max_bytes]


def encode(words, bits_per_symbol: int = 8, max_bytes: int = 10) -> torch.Tensor:
    """-> LongTensor (N, L) with L = max_bytes * 8 / bits_per_symbol."""
    if (max_bytes * 8) % bits_per_symbol:
        raise ValueError("bits_per_symbol must divide max_bytes * 8")
    k = bits_per_symbol
    out = []
    for w in words:
        bits = [(by >> (7 - j)) & 1
                for by in w.encode("utf-8").ljust(max_bytes, b"\x00")
                for j in range(8)]
        out.append([int("".join(map(str, bits[i:i + k])), 2)
                    for i in range(0, len(bits), k)])
    return torch.tensor(out, dtype=torch.long)


def split_indices(n: int, n_train: int = 60_000, n_test: int = 10_000, seed: int = 0):
    """The train/test permutation itself, so raw words can be split in
    alignment with their encoded rows (the word-level floor needs strings)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)[: n_train + n_test]
    return perm[:n_train], perm[n_train:]


def split(X, n_train: int = 60_000, n_test: int = 10_000, seed: int = 0):
    tr, te = split_indices(X.shape[0], n_train, n_test, seed)
    return X[tr], X[te]


def legal_dims(length: int, r: int, alphabet: int):
    """Bond dims that admit a canonical chain, tapering the exit as required.

    Canonicality needs d[i] <= V * d[i+1], and the final core must be a tight
    frame, so d[-1] <= V. At V=256 this is vacuous; at V=2 it forces a taper
    (..., 8, 4, 2). Getting this wrong yields an unnormalised model whose loss
    runs below the entropy of the data -- the tell that caught it.
    """
    dims = [min(r, alphabet)]
    for _ in range(length - 1):
        dims.append(min(r, alphabet * dims[-1]))
    return dims[::-1]
