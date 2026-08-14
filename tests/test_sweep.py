"""Checks for the DMRG-style sweep trainer (src/ippitsu/sweep.py).

(a) exactness: brute-force Z against the mixed-gauge shortcut, at several
    active-site positions, on an instance small enough to enumerate.
(b) gauge invariance: shifting the center must not change psi(x).
(c) memorisation: THE property sweep training promises over end-to-end SGD.
    If this fails it is a major, reportable finding -- not something to paper
    over with a tolerance bump.
"""
import math

import torch

from ippitsu.sweep import (SweepChain, _build_left_stack, _build_right_stack,
                            _shift_left, _shift_right, sweep_train)


def _psi(model, xb):
    with torch.no_grad():
        v = torch.ones(xb.shape[0], 1)
        for i in range(model.L):
            v = torch.bmm(v.unsqueeze(1), model.cores[i][xb[:, i]]).squeeze(1)
        return v.squeeze(1)


def test_exactness_and_z_shortcut():
    torch.manual_seed(0)
    L, V, r = 5, 2, 4
    model = SweepChain(L, V, r)
    assert model.residual() < 1e-5

    allx = torch.tensor([[(n >> j) & 1 for j in range(L - 1, -1, -1)]
                         for n in range(V ** L)])
    with torch.no_grad():
        psi = _psi(model, allx)
        Z_brute = float((psi ** 2).sum())
    with torch.no_grad():
        Z_shortcut0 = float((model.cores[model.center] ** 2).sum())
    assert abs(Z_brute - Z_shortcut0) < 1e-4

    with torch.no_grad():
        p = torch.exp(-model.nll(allx))
    assert abs(float(p.sum()) - 1.0) < 1e-5

    # move the center around and recheck the shortcut against brute Z each time
    N = allx.shape[0]
    L_env, L_ls = torch.ones(N, 1), torch.zeros(N)
    for k in range(model.L - 1):
        L_env, L_ls = _shift_right(model, k, allx, L_env, L_ls)
        model.center = k + 1
        assert model.residual() < 1e-5
        with torch.no_grad():
            Z_shortcut = float((model.cores[model.center] ** 2).sum())
        assert abs(Z_shortcut - Z_brute) < 1e-4, f"center={model.center}"


def test_gauge_invariance_under_shifts():
    torch.manual_seed(1)
    L, V, r = 6, 2, 4
    model = SweepChain(L, V, r)
    xb = torch.randint(0, V, (200, L))
    psi0 = _psi(model, xb)

    N = xb.shape[0]
    L_env, L_ls = torch.ones(N, 1), torch.zeros(N)
    for k in range(model.L - 1):
        L_env, L_ls = _shift_right(model, k, xb, L_env, L_ls)
        model.center = k + 1
    psi_mid = _psi(model, xb)
    assert torch.allclose(psi0, psi_mid, atol=1e-6, rtol=1e-4)

    R_env, R_ls = torch.ones(N, 1), torch.zeros(N)
    for k in range(model.L - 1, 0, -1):
        R_env, R_ls = _shift_left(model, k, xb, R_env, R_ls)
        model.center = k - 1
    psi_back = _psi(model, xb)
    assert torch.allclose(psi0, psi_back, atol=1e-6, rtol=1e-4)
    assert model.residual() < 1e-5


def test_environment_stacks_agree_with_brute_contraction():
    torch.manual_seed(2)
    L, V, r = 5, 2, 4
    model = SweepChain(L, V, r)
    xb = torch.randint(0, V, (50, L))
    R_stack, R_ls_stack = _build_right_stack(model.cores, xb)
    for k in range(L - 1):
        with torch.no_grad():
            v = torch.ones(xb.shape[0], 1)
            for i in range(L - 1, k, -1):
                v = torch.bmm(model.cores[i][xb[:, i]], v.unsqueeze(2)).squeeze(2)
                v = v / (v.norm(dim=1, keepdim=True) + 1e-30)
        # compare directions only (scale is carried separately in R_ls_stack)
        got = R_stack[k]
        cos = (got * v).sum(dim=1) / (got.norm(dim=1) * v.norm(dim=1) + 1e-30)
        assert torch.allclose(cos.abs(), torch.ones_like(cos), atol=1e-4)


def test_memorisation():
    """~20 distinct random strings; a few sweeps should reach ~log2(20) bits."""
    torch.manual_seed(3)
    L, V, r, n = 8, 2, 16, 20
    xb = torch.randint(0, V, (n, L))
    xb = torch.unique(xb, dim=0)
    assert xb.shape[0] >= n - 2, "collisions ate too many of the random strings"
    n = xb.shape[0]
    target = math.log2(n)

    model = SweepChain(L, V, r)
    res = sweep_train(model, xb, xb, n_sweeps=6, steps_per_site=20, lr=0.05,
                       bs=n, log=lambda *a: None)
    assert res["residual"] < 1e-4
    assert res["test_bits"] < target + 0.5, (
        f"sweep training failed to memorise {n} strings: "
        f"{res['test_bits']:.2f} bits vs floor {target:.2f}")
