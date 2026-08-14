"""Exact gauge canonicalization: FreeChain -> CanonicalChain, identical psi(x).

A FreeChain has the same gauge freedom as any matrix-product state: inserting
any invertible G between cores i and i+1 -- replacing A_i[x] with A_i[x] @ G
and A_{i+1}[x] with G^{-1} @ A_{i+1}[x] -- leaves every psi(x) unchanged. Right
canonical form (sum_x C[x] C[x]^T = I) is one particular gauge choice, reached
here by sweeping that freedom from the exit end back to the boundary vl, one
symmetric matrix square root at a time. `canonicalize` performs that sweep
exactly (float64, no gradient) and hands back a CanonicalChain whose psi(x) is
the FreeChain's, bit for bit up to float rounding -- not a retrained
approximation of it.

The point is to separate two things measured.json has so far conflated:
whether canonical form is a worse *representation* of the data, or merely a
harder thing to *train into* directly. If canonicalizing a trained FreeChain
reproduces its held-out bits/word, the measured canonical-vs-free gap is a
training artifact, not a modelling cost -- and the gap should be argued about
in those terms from here on.
"""
import torch

from . import data
from .chain import CanonicalChain, FreeChain

__all__ = ["canonicalize"]


def _sym_sqrt(G: torch.Tensor):
    """Symmetric PSD square root and inverse via eigh: S @ S == G, S @ Sinv == I.

    Eigenvalues below lam_max * 1e-14 are clamped before the reciprocal square
    root. Returns (S, Sinv, largest eigenvalue of S, whether clamping engaged)
    -- clamping engaging means the Gram was rank-deficient, worth reporting.
    """
    G = (G + G.T) / 2
    lam, W = torch.linalg.eigh(G)
    lam_max = lam.max()
    thresh = lam_max * 1e-14
    clamped = bool((lam < thresh).any())
    lam_c = lam.clamp_min(thresh)
    S = (W * lam_c.sqrt()) @ W.T
    Sinv = (W * lam_c.rsqrt()) @ W.T
    smax = lam_c.max().sqrt()
    return S, Sinv, smax, clamped


def canonicalize(free: FreeChain) -> CanonicalChain:
    """Sweep a trained FreeChain into right-canonical form, same distribution.

    Right to left: fix the exit core to a tight frame (sum_x e[x] e[x]^T = I),
    then each inner core to sum_x C[x] C[x]^T = I in turn, absorbing the
    compensating factor S into the neighbour on the left at every step, ending
    at vl. Every S is divided by its own largest eigenvalue before absorbing --
    a global, x-independent rescale at each position. Those rescales telescope
    into one overall scale on vl, which CanonicalChain discards anyway (its
    forward pass always uses vl / vl.norm()); the divide is pure conditioning,
    it changes no probability. model.residual() and an elementwise psi(x)
    comparison against the source FreeChain are what actually certify this,
    not the argument above -- see tests/test_gauge.py.
    """
    L, V, r = free.L, free.V, free.r
    dims = data.legal_dims(L, r, V)
    if dims != [r] * L:
        raise ValueError(f"gauge sweep assumes uniform bond r={r} throughout "
                          f"(data.legal_dims gave {dims}); FreeChain has no "
                          "tapering to match a tapered canonical target")

    model = CanonicalChain(dims, V)
    clamped_any = False

    with torch.no_grad():
        cores = [free.cores_raw[i].double().clone() for i in range(L)]
        vl = free.vl.double().clone()
        vr = free.vr.double().clone()

        # Exit core: E[x] = A_L[x] @ vr, tightened to e^T e = I.
        E = torch.einsum("xij,j->xi", cores[L - 1], vr)
        S, Sinv, smax, clamped = _sym_sqrt(E.T @ E)
        clamped_any |= clamped
        e = E @ Sinv
        if L > 1:
            cores[L - 2] = torch.einsum("xij,jk->xik", cores[L - 2], S / smax)
        else:
            vl = (S / smax) @ vl

        # Inner cores, right to left: sum_x C[x] C[x]^T = I, absorb leftward.
        for pos in range(L - 2, -1, -1):
            B = cores[pos]
            S, Sinv, smax, clamped = _sym_sqrt(torch.einsum("xij,xkj->ik", B, B))
            clamped_any |= clamped
            C = torch.einsum("ij,xjk->xik", Sinv, B)
            model.raw[f"s{pos}"].copy_(
                C.permute(1, 0, 2).reshape(r, V * r).T.float())
            if pos > 0:
                cores[pos - 1] = torch.einsum("xij,jk->xik", cores[pos - 1], S / smax)
            else:
                vl = (S / smax) @ vl

        model.exit_raw.copy_(e.float())
        model.vl.copy_((vl / vl.norm()).float())

    model.gauge_clamped = clamped_any
    return model
