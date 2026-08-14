"""Gauge canonicalization must reproduce the source FreeChain's psi(x) exactly.

If these don't pass, the measured canonical-vs-free gap cannot be blamed on
training difficulty -- the transform itself would be broken.
"""
import math

import torch

from ippitsu.chain import FreeChain
from ippitsu.gauge import canonicalize


def _compare(free, canon, xb, rtol=1e-4, atol=1e-6):
    with torch.no_grad():
        p_free = torch.exp(-free.nll(xb))
        p_canon = torch.exp(-canon.nll(xb))
    assert torch.allclose(p_canon, p_free, rtol=rtol, atol=atol), \
        f"max abs diff {(p_canon - p_free).abs().max():.3e}"
    return p_free, p_canon


def test_exhaustive_random_init():
    torch.manual_seed(0)
    L, V, r = 4, 4, 3
    free = FreeChain(L, V, r)
    canon = canonicalize(free)

    allx = torch.tensor([[a, b, c, d] for a in range(V) for b in range(V)
                         for c in range(V) for d in range(V)])
    p_free, p_canon = _compare(free, canon, allx)
    assert abs(float(p_canon.sum()) - 1.0) < 1e-5
    assert canon.residual() < 1e-5


def test_exhaustive_after_training():
    """Trained cores are less benign than random init -- exercise that path."""
    torch.manual_seed(1)
    L, V, r = 4, 4, 3
    free = FreeChain(L, V, r)
    Xtr = torch.randint(0, V, (256, L))
    opt = torch.optim.Adam(free.parameters(), lr=0.02)
    for _ in range(50):
        idx = torch.randint(0, Xtr.shape[0], (64,))
        loss = free.nll(Xtr[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    canon = canonicalize(free)
    allx = torch.tensor([[a, b, c, d] for a in range(V) for b in range(V)
                         for c in range(V) for d in range(V)])
    p_free, p_canon = _compare(free, canon, allx)
    assert abs(float(p_canon.sum()) - 1.0) < 1e-5
    assert canon.residual() < 1e-5


def test_byte_scale_smoke():
    torch.manual_seed(2)
    L, V, r = 10, 256, 8
    free = FreeChain(L, V, r)
    canon = canonicalize(free)
    assert canon.residual() < 1e-4

    xb = torch.randint(0, V, (500, L))
    with torch.no_grad():
        bits_free = free.nll(xb) / math.log(2)
        bits_canon = canon.nll(xb) / math.log(2)
    assert abs(float(bits_free.mean() - bits_canon.mean())) < 1e-3
