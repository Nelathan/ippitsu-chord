"""Retractions onto orthogonal / Stiefel manifolds.

The single most expensive mistake of this project lived here. See README, LESSONS.
Muon's quintic Newton-Schulz iteration is *deliberately* non-convergent: it pushes
singular values into a band around 1 and stops. That is correct for an optimizer
and silently wrong for a parameterisation, where exactness is the whole point.

Everything in this module is checked by tests/test_canonical.py. Do not swap a
retraction here without re-running them.
"""
import torch

__all__ = ["polar", "cayley", "canonical_residual", "muon_quintic"]


def polar(G: torch.Tensor, steps: int = 15) -> torch.Tensor:
    """Convergent Newton-Schulz polar factor. Reaches ~1e-7 orthogonality.

    Batched over leading dims. For tall inputs returns orthonormal columns.
    """
    X = G.float()
    X = X / (torch.linalg.matrix_norm(X, 2, dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        X = 1.5 * X - 0.5 * (X @ (X.mT @ X))
    return X


def muon_quintic(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Muon's approximate orthogonalisation. Fine for gradients, NOT a retraction.

    Kept only so the failure is reproducible: its orthogonality residual oscillates
    around 2e-1..5e-1 regardless of `steps`.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if tall else X


def cayley(skew_params: torch.Tensor, n: int) -> torch.Tensor:
    """Exactly orthogonal n x n matrix from n(n-1)/2 free parameters.

    Cayley transform: (I - S/2)^-1 (I + S/2) for skew S. Exact by construction,
    smooth matmul+solve gradients, covers SO(n) only (det = +1).
    """
    idx = torch.tril_indices(n, n, -1)
    S = torch.zeros(n, n, dtype=skew_params.dtype)
    S[idx[0], idx[1]] = skew_params
    S = S - S.T
    identity = torch.eye(n, dtype=skew_params.dtype)
    return torch.linalg.solve(identity - S / 2, identity + S / 2)


def canonical_residual(cores) -> float:
    """max_i || sum_x A_i[x] A_i[x]^T - I ||_max over a list of (V, d_in, d_out) cores.

    This is the invariant that makes the partition function identically 1.
    Assert it below 1e-4 before believing any likelihood this repo prints.
    """
    worst = 0.0
    for A in cores:
        d_in = A.shape[1]
        gram = torch.einsum("xij,xkj->ik", A, A)
        worst = max(worst, float((gram - torch.eye(d_in)).abs().max()))
    return worst
