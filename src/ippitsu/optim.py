"""Optimisers.

Aurora here is a *reconstruction* from the description in tilde-research's
release, not their code. Their published polar routine (CANS-12) is not
reproduced; this uses the convergent Newton-Schulz iteration instead. Treat any
Aurora-vs-Adam number from this repo as provisional until checked against the
reference implementation. See REFERENCES.

Motivation: every parameter in a canonical chain is a tall matrix -- a lock is
(V*d_out, d_in), which at V=256, d=8 is 2048x8, aspect ratio 256:1. Muon's polar
factor does not maintain uniform row norms on tall matrices; Aurora targets
exactly that. Whether it helps *here* is unresolved, because the retraction
discards row norms before the forward pass sees them (PLAN, Q4).
"""
import math

from .ortho import polar

__all__ = ["aurora_"]


def aurora_(W, G, momentum_buf, eta, weight_decay=0.025, mu=0.95,
            pp_iterations=2, pp_beta=0.5):
    """In-place leverage-aware update. Falls back to Muon-style for square/wide."""
    momentum_buf.mul_(mu).add_(G)
    g = G.add(momentum_buf, alpha=mu)
    n_rows, n_cols = g.shape[-2], g.shape[-1]
    orthogonal = polar(g)
    if n_rows > n_cols:
        target = math.sqrt(n_cols / n_rows)
        for _ in range(pp_iterations):
            rn = orthogonal.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            orthogonal = polar(orthogonal * (target / rn) ** pp_beta)
    W.mul_(1 - eta * weight_decay)
    W.add_(orthogonal.to(W.dtype), alpha=-eta * max(1.0, n_rows / n_cols) ** 0.5)
