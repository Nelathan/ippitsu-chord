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

from ippitsu.gauge import _sym_sqrt
from ippitsu.sweep import (
    SweepChain,
    _build_right_stack,
    _cosine_lr,
    _left_partition,
    _mup_lr_scale,
    _shift_left,
    _shift_right,
    sweep_train,
)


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


def _psi_ctx(model, xb, v0):
    """psi_v(x) for a fixed entry vector v0, brute force."""
    with torch.no_grad():
        v = v0.expand(xb.shape[0], -1).clone()
        for i in range(model.L):
            v = torch.bmm(v.unsqueeze(1), model.cores[i][xb[:, i]]).squeeze(1)
        return v.squeeze(1)


def _right_canonicalize_site0(model):
    """Make site 0 right-canonical too, so every site is -- the state in which
    the chain is a POVM on R^c."""
    with torch.no_grad():
        A = model.cores[0].data.double()
        V, d_in, d_out = A.shape
        M = A.permute(1, 0, 2).reshape(d_in, V * d_out)
        _, Sinv, _, _ = _sym_sqrt(M @ M.T)
        Q = (Sinv @ M).reshape(d_in, V, d_out).permute(1, 0, 2)
        model.cores[0].data.copy_(Q.float())


def test_entry_bond_is_a_povm():
    """sum over all strings of psi_x psi_x^T = I_c when every site is
    right-canonical. This is the premise behind the log2(c) Holevo ceiling on
    how much context the entry bond can carry (PLAN Q3), so it is checked
    rather than argued."""
    for c, V, L, r in [(4, 2, 5, 8), (8, 2, 7, 16), (3, 4, 3, 8)]:
        torch.manual_seed(0)
        model = SweepChain(L, V, r, entry=c)
        _right_canonicalize_site0(model)
        E = model.partition_matrix()
        assert (E - torch.eye(c)).abs().max() < 1e-4, f"c={c} V={V} L={L}"


def test_conditioned_z_matches_brute_force_at_every_center():
    """The mixed-gauge shortcut Z = ||A_center||_F^2 is FALSE once c > 1: the
    telescoping enters from the left as v v^T, not the identity. The trainer
    propagates sum_x A_k[x] A_k[x]^T back through the left-canonical sites to
    get E_0 instead. Brute-force both, at every center."""
    torch.manual_seed(0)
    c, L, V, r = 4, 5, 2, 8
    model = SweepChain(L, V, r, entry=c)
    allx = torch.tensor([[(n >> j) & 1 for j in range(L - 1, -1, -1)]
                         for n in range(V ** L)])
    N = allx.shape[0]

    def brute_Z(j):
        e = torch.zeros(1, c)
        e[0, j] = 1.0
        return float((_psi_ctx(model, allx, e) ** 2).sum())

    # the partition matrix agrees with brute force for every basis context
    E = model.partition_matrix()
    for j in range(c):
        assert abs(float(E[j, j]) - brute_Z(j)) < 1e-3, f"context {j}"

    # and so does the trainer's E_0 form, at every center position
    L_env, L_ls = torch.eye(c)[torch.zeros(N, dtype=torch.long)], torch.zeros(N)
    naive_ever_wrong = False
    for k in range(model.L - 1):
        with torch.no_grad():
            H = torch.einsum("xij,xkj->ik", model.cores[k], model.cores[k])
            E0 = _left_partition(model.cores, k, H)
            Zc = torch.diagonal(E0)
            naive = float((model.cores[k] ** 2).sum())
        for j in range(c):
            assert abs(float(Zc[j]) - brute_Z(j)) < 1e-3, f"center={k} context={j}"
            if abs(naive - brute_Z(j)) > 1e-2:
                naive_ever_wrong = True
        L_env, L_ls = _shift_right(model, k, allx, L_env, L_ls)
        model.center = k + 1
        assert model.residual() < 1e-5

    # and the shortcut really is wrong here -- if this ever stops being true,
    # the test above has stopped testing anything.
    assert naive_ever_wrong, "||A_center||_F^2 happened to be right; check the fixture"


def test_conditioned_probabilities_sum_to_one_per_context():
    torch.manual_seed(0)
    c, L, V, r = 4, 5, 2, 8
    model = SweepChain(L, V, r, entry=c)
    allx = torch.tensor([[(n >> j) & 1 for j in range(L - 1, -1, -1)]
                         for n in range(V ** L)])
    for j in range(c):
        cb = torch.full((allx.shape[0],), j, dtype=torch.long)
        with torch.no_grad():
            p = torch.exp(-model.nll(allx, cb))
        assert abs(float(p.sum()) - 1.0) < 1e-4, f"context {j}"


def test_continuous_context_is_normalised():
    """A context that never repeats must still give an exactly normalised
    distribution -- PLAN Q7 feeds the entry bond arbitrary points on the
    sphere, and each one has to define a real probability distribution."""
    torch.manual_seed(0)
    c, L, V, r = 4, 5, 2, 8
    model = SweepChain(L, V, r, entry=c)
    _right_canonicalize_site0(model)
    allx = torch.tensor([[(n >> j) & 1 for j in range(L - 1, -1, -1)]
                         for n in range(V ** L)])
    g = torch.Generator().manual_seed(7)
    for _ in range(5):
        v = torch.randn(1, c, generator=g)
        v = v / v.norm()
        vb = v.expand(allx.shape[0], -1).contiguous()
        with torch.no_grad():
            p = torch.exp(-model.nll(allx, vb))
        assert abs(float(p.sum()) - 1.0) < 1e-4, f"v={v.tolist()}"


def test_cosine_lr_warmup_peak_and_floor():
    """Warms up from 0 to lr over the first 5% of sweeps, ends at 5% of lr,
    and never dips below the floor or exceeds the peak in between."""
    n_sweeps, lr = 101, 0.01  # n_sweeps - 1 = 100, so 5% warmup lands on sweep 5 exactly
    assert _cosine_lr(0, n_sweeps, lr) == 0.0
    assert abs(_cosine_lr(5, n_sweeps, lr) - lr) < 1e-9
    assert abs(_cosine_lr(n_sweeps - 1, n_sweeps, lr) - 0.05 * lr) < 1e-9
    values = [_cosine_lr(sw, n_sweeps, lr) for sw in range(n_sweeps)]
    assert all(0.0 <= v <= lr + 1e-9 for v in values)  # warmup rises from 0
    assert all(0.05 * lr - 1e-9 <= v for v in values[5:])  # post-warmup floor


def test_cosine_lr_single_sweep_is_flat():
    assert _cosine_lr(0, 1, 0.01) == 0.01


def test_mup_lr_scale_anchors_plateau_and_inverts_with_fan_in():
    """Plateau fan-in (d_in == r) is untouched; a wider entry gets a smaller
    scale and a narrower taper site gets a larger one -- 1/fan_in, not the
    step-count schedule's fan-in-proportional direction."""
    r = 256
    assert _mup_lr_scale(r, r) == 1.0
    assert _mup_lr_scale(1024, r) < 1.0
    assert _mup_lr_scale(8, r) > 1.0
