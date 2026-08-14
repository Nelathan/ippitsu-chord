"""n-gram baselines over the same symbol chains, for calibration.

Without these the MPS numbers are unanchored. The first useful result of the
project was noticing an MPS variant losing to a byte bigram.
"""
import math
from collections import Counter, defaultdict

import torch

__all__ = ["ngram_bits", "word_unigram_bits"]


def ngram_bits(Xtr: torch.Tensor, Xte: torch.Tensor, order: int,
               alphabet: int, alpha: float = 0.1) -> float:
    """Held-out bits per word for an add-alpha smoothed n-gram over symbols."""
    counts = defaultdict(lambda: defaultdict(float))
    for row in Xtr.tolist():
        ctx = ()
        for sym in row:
            counts[ctx[-order:] if order else ()][sym] += 1.0
            ctx = ctx + (sym,)
    total = 0.0
    for row in Xte.tolist():
        ctx = ()
        for sym in row:
            key = ctx[-order:] if order else ()
            tab = counts.get(key)
            if tab is None:
                total += math.log2(alphabet)
            else:
                denom = sum(tab.values()) + alpha * alphabet
                total += -math.log2((tab.get(sym, 0.0) + alpha) / denom)
            ctx = ctx + (sym,)
    return total / Xte.shape[0]


def word_unigram_bits(words_tr, words_te, max_bytes: int = 10,
                      escape: float = 0.01, alpha: float = 0.1) -> float:
    """Held-out bits/word for a word-frequency lookup table.

    On a frequency-weighted corpus this — not a byte n-gram — is the floor
    that matters: most test mass is words already seen in training, and any
    model may implement this table. Unseen words escape (with mass `escape`)
    to an add-alpha byte bigram over the padded string. On a deduplicated
    list the table is useless by construction; here it is the bar to clear.
    """
    counts = Counter(words_tr)
    n = len(words_tr)
    big = defaultdict(Counter)
    for w in words_tr:
        ctx = -1
        for by in w.encode("utf-8").ljust(max_bytes, b"\x00"):
            big[ctx][by] += 1.0
            ctx = by

    def bigram_bits(w):
        ctx, bits = -1, 0.0
        for by in w.encode("utf-8").ljust(max_bytes, b"\x00"):
            tab = big.get(ctx)
            if tab is None:
                bits += math.log2(256)
            else:
                denom = sum(tab.values()) + alpha * 256
                bits += -math.log2((tab.get(by, 0.0) + alpha) / denom)
            ctx = by
        return bits

    total = 0.0
    for w in words_te:
        p = (1 - escape) * counts.get(w, 0) / n + escape * 2 ** (-bigram_bits(w))
        total += -math.log2(p)
    return total / len(words_te)
