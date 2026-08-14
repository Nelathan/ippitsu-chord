"""n-gram baselines over the same symbol chains, for calibration.

Without these the MPS numbers are unanchored. The first useful result of the
project was noticing an MPS variant losing to a byte bigram.
"""
import math
from collections import defaultdict

import torch

__all__ = ["ngram_bits"]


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
