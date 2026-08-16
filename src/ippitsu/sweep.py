"""Sweep-trained (DMRG-style) Born MPS, optionally conditioned at the entry bond.

Self-contained: does not import chain.py or ortho.py, only lifts the eigh
symmetric-square-root helper from gauge.py (`_sym_sqrt`, no gradient, exact).

Representation: cores A_i of shape (V, d_{i-1}, d_i) for i = 0..L-1 (0-indexed),
with a right boundary d_L = 1 and a left boundary d_0 = c. The unconditioned
chain is c = 1 -- a plain vector-in, vector-out MPS, not the trainable-boundary
convention chain.py uses -- and psi(x) = A_0[x_0] @ ... @ A_{L-1}[x_{L-1}] is a
scalar. With c > 1 the chain is read from a context vector v in R^c:

    psi_v(x) = v^T A_0[x_0] @ ... @ A_{L-1}[x_{L-1}]

Interior dims taper from both ends: d_i = min(r, c * V**i, V**(L-i)). The two
V-powers are not tuning, they are the envelope of what is knowable at that cut
-- after i symbols there are at most c * V**i distinct histories, and with L-i
symbols left at most V**(L-i) distinguishable futures -- and the c factor is
what conditioning adds to the left end. The exit taper is additionally forced
by arithmetic: right-canonicality needs d_in <= V * d_out, so the final core
cannot exceed V. See data.legal_dims for the same reasoning.

Mixed-canonical gauge around an active site k: sites < k are left-canonical
(reshape A_i to (V*d_in, d_out); M^T M = I), sites > k are right-canonical
(sum_x A[x] A[x]^T = I, the chain.py/gauge.py convention).

The partition function needs care here, because the familiar shortcut is a
special case that conditioning breaks. In the unconditioned chain

    Z = sum_x psi(x)^2 = ||A_k||_F^2

exactly, because every other site contracts to an identity against itself and
the chain telescopes down to the one core carrying no constraint. That
telescoping enters from the left boundary as a scalar 1. A context vector
enters as v v^T instead, which is not the identity, so left-canonical cores no
longer collapse and the shortcut silently overstates or understates Z -- in
whichever direction happens to flatter the loss. The general statement is

    Z(v) = <G_k(v), sum_x A_k[x] A_k[x]^T>,   G_0(v) = v v^T,
    G_{i+1}(v) = sum_x A_i[x]^T G_i(v) A_i[x]

where G_k is the context Gram propagated through the left-canonical sites. At
c = 1, G_i = I for every i (that is exactly what left-canonicality says), and
the expression collapses back to ||A_k||_F^2. So the shortcut is recovered,
not replaced. G_k does not depend on A_k, so it is computed once per site
visit and reused across the site's Adam steps.

For evaluation, `nll` does not rely on the gauge at all: it contracts the exact
partition matrix E_0 = sum_x Psi_x Psi_x^T by backward recursion and reports
Z = v^T E_0 v. When every site is right-canonical E_0 is the identity and
Z = ||v||^2 = 1 -- the chain is then a POVM on R^c, brute-forced in
tests/test_sweep.py. That identity is what caps the entry bond at log2(c) bits
of context (Holevo); see PLAN Q3.

Training is one Adam micro-optimisation of the active core at a time (a DMRG
"one-site" sweep, no direct two-site update / SVD truncation): minimise batch
NLL = mean[log Z - 2 log|psi(x)|] with psi(x) = l_x^T A_k[x_k] r_x, where l_x,
r_x are cached environments -- contractions of the already-canonical sites to
the left/right of k against the sample's own symbols. Per-sample environment
norms are tracked with running log-scales exactly as FreeChain.nll and
CanonicalChain.log_amplitude do, so an 80-deep contraction cannot under/overflow
float32.

Environments: the "just-visited" side of the sweep grows by one site per shift,
so it is updated incrementally (one batched matrix-vector product per sample).
The "not-yet-visited" side shrinks by one site per shift; that direction cannot
be built by extending the previous value (it would require inverting a core), so
it is precomputed once per half-sweep by a single backward (or forward) pass
over the untouched far side and consumed by indexing -- still never recomputed
from scratch inside the sweep. The context Gram follows the same asymmetry: it
extends by one site on the way right, and is precomputed as a stack on the way
left.
"""
import math
import time

import torch

from .gauge import _sym_sqrt

__all__ = ["SweepChain", "sweep_train"]


def _taper(length: int, alphabet: int, r: int, entry: int = 1):
    """Bond dims for a chain with a c-dimensional entry.

    Three bounds meet here. Two are what is knowable: at most entry * V**i
    distinct histories after i symbols, at most V**(L-i) distinguishable
    futures with L-i left. The third only bites for a wide entry -- since
    right-canonicality needs d_i <= V * d_{i+1}, a bond can shrink by at most
    a factor of V per site, so descending from c forces d_i >= c / V**i. A
    wide entry therefore pays for a funnel on the way in, and that funnel is
    where a projection matrix would otherwise have sat.

    At entry = 1 the floor is vacuous and this is the old
    min(r, V**i, V**(L-i)).
    """
    dims = [entry]
    for i in range(1, length):
        floor = -(-entry // alphabet ** i)  # ceil, the descent constraint
        dims.append(min(max(r, floor), entry * alphabet ** i,
                        alphabet ** (length - i)))
    dims.append(1)
    for i, (d_in, d_out) in enumerate(zip(dims, dims[1:])):
        if d_in > alphabet * d_out:
            raise ValueError(
                f"site {i}: d_in={d_in} > V*d_out={alphabet}*{d_out}; no core with "
                "orthonormal rows exists at that shape (see module docstring)")
    return dims


class SweepChain(torch.nn.Module):
    """Born MPS trained one core at a time. See module docstring for the gauge.

    `entry` is the width c of the entry bond, i.e. the dimension of the context
    vector the chain is read from. c = 1 is the unconditioned chain.
    """

    def __init__(self, length: int, alphabet: int, r: int, entry: int = 1):
        super().__init__()
        self.L, self.V, self.r, self.c = length, alphabet, r, entry
        self.dims = _taper(length, alphabet, r, entry)
        cores = []
        for i in range(length):
            d_in, d_out = self.dims[i], self.dims[i + 1]
            cores.append(torch.randn(alphabet, d_in, d_out) / math.sqrt(max(d_in, 1)))
        self.cores = torch.nn.ParameterList([torch.nn.Parameter(c) for c in cores])
        self.center = 0
        self._right_canonicalize_all()

    def context_vectors(self, cb, batch: int):
        """Context -> unit boundary vectors in R^c.

        `cb` may be integer labels, which become one-hot basis vectors, or an
        (N, c) float tensor used directly and renormalised. The float path is
        what a dense context needs -- an LLM hidden state, or the noisy labels
        of PLAN Q7 -- and nothing about the chain below changes between them.
        """
        if self.c == 1:
            return torch.ones(batch, 1)
        if cb is None:
            raise ValueError(f"chain has entry width c={self.c}; context required")
        if cb.dtype.is_floating_point:
            if cb.shape != (batch, self.c):
                raise ValueError(f"context vectors must be {(batch, self.c)}, "
                                 f"got {tuple(cb.shape)}")
            return cb / (cb.norm(dim=1, keepdim=True) + 1e-30)
        return torch.nn.functional.one_hot(cb, self.c).float()

    def _right_canonicalize_all(self):
        """Make sites 1 .. L-1 right-canonical at init, leaving site 0 as the
        (unconstrained) center -- the standard "start the first sweep from the
        left" DMRG initialisation.

        There is no prior psi(x) to preserve here (this runs once, on a fresh
        random init, before training ever sees the model), so each site is
        orthonormalized *independently* -- project A's (d_in, V*d_out) row
        matrix onto orthonormal rows via the eigh polar factor -- with no
        absorption into the neighbour at all. Two numerical traps live in the
        chained-absorption alternative, both hit in practice: with a large
        alphabet the absorbed factors compound into an astronomically scaled
        center core that stalls Adam (observed ~1e24 at V=256, L=10), and at
        tight-frame taper sites (d_in = V*d_out, e.g. 32 = 2*16 on the binary
        chain) the chained Gram is near-singular and its inversion leaves a
        residual above the 1e-4 gate. Direct per-site orthonormalization has
        neither problem. Later, per-shift canonicalization during training
        (_shift_right/_shift_left) absorbs the full compensating factor
        exactly -- psi(x) genuinely must not move there -- and is tested
        accordingly.
        """
        with torch.no_grad():
            for i in range(1, self.L):
                A = self.cores[i].data.double()
                V, d_in, d_out = A.shape
                M = A.permute(1, 0, 2).reshape(d_in, V * d_out)
                _, Sinv, _, _ = _sym_sqrt(M @ M.T)
                Q = (Sinv @ M).reshape(d_in, V, d_out).permute(1, 0, 2)
                self.cores[i].data.copy_(Q.float())
        self.center = 0

    def partition_matrix(self):
        """E_0 = sum over all strings x of Psi_x Psi_x^T, a (c, c) matrix.

        Exact and gauge-independent, by the backward recursion
        E_i = sum_x A_i[x] E_{i+1} A_i[x]^T. Z(v) = v^T E_0 v. When the chain
        is fully right-canonical this is the identity, which is the POVM
        property the log2(c) context bound rests on.
        """
        with torch.no_grad():
            E = torch.ones(1, 1)
            for i in range(self.L - 1, -1, -1):
                A = self.cores[i]
                E = torch.matmul(torch.matmul(A, E), A.transpose(1, 2)).sum(0)
        return E

    def nll(self, xb, cb=None):
        """Held-out negative log-likelihood in nats, gauge-independent.

        Z is contracted exactly rather than taken from the mixed-gauge
        shortcut, so this is a genuine check on the training path rather than a
        restatement of it.
        """
        B = xb.shape[0]
        ctx = self.context_vectors(cb, B)
        v = ctx
        log_amp = torch.zeros(B)
        for i in range(self.L):
            A = self.cores[i]
            v = _gather_free_matmul(v, A, xb[:, i])
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            log_amp = log_amp + torch.log(s.squeeze(1))
        amp = v.squeeze(1)
        log_p_unnorm = 2 * log_amp + torch.log(amp * amp + 1e-30)
        E = self.partition_matrix()
        logZ = torch.log(torch.einsum("bi,ij,bj->b", ctx, E, ctx) + 1e-30)
        return logZ - log_p_unnorm

    def residual(self) -> float:
        """max deviation from the claimed mixed-canonical gauge around center.

        Sites left of center must be left-canonical (sum_x A[x]^T A[x] = I on
        the out bond); sites right of center must be right-canonical (sum_x
        A[x] A[x]^T = I on the in bond, chain.py's convention). Assert < 1e-4
        before trusting the training path's Z.
        """
        worst = 0.0
        with torch.no_grad():
            for i in range(self.L):
                A = self.cores[i]
                if i < self.center:
                    gram = torch.einsum("xij,xik->jk", A, A)
                elif i > self.center:
                    gram = torch.einsum("xij,xkj->ik", A, A)
                else:
                    continue
                d = gram.shape[0]
                worst = max(worst, float((gram - torch.eye(d)).abs().max()))
        return worst


def _gather_free_matmul(v, A, x, transpose=False):
    """v[n] @ A[x[n]] (or A[x[n]] @ v[n] when transpose), without ever
    materialising A[x].

    The obvious `A[x]` gather builds an (N, d_in, d_out) tensor. That is
    harmless while bonds are tens wide, and catastrophic once the entry bond
    is hundreds: at N = 46k and a (512, 256) core it is 24 GB, and the machine
    thrashes rather than fails, which reads as "the contraction is slow"
    instead of "you allocated 24 GB". Grouping the batch by symbol does the
    same arithmetic in the same order with none of it.
    """
    N, V = x.shape[0], A.shape[0]
    d_out = A.shape[1] if transpose else A.shape[2]
    parts, idxs = [], []
    for s in range(V):
        idx = (x == s).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        vs = v.index_select(0, idx)
        parts.append(vs @ A[s].t() if transpose else vs @ A[s])
        idxs.append(idx)
    out = v.new_zeros(N, d_out)
    return out.index_put((torch.cat(idxs),), torch.cat(parts))


def _left_partition(cores, k, H):
    """E_0 (c x c) such that Z(v) = v^T E_0 v, given H = sum_x A_k[x] A_k[x]^T.

    Backward recursion E_i = sum_x A_i[x] E_{i+1} A_i[x]^T over the sites left
    of the center, with the right side already telescoped to the identity by
    right-canonicality. Differentiable in H and hence in the active core; the
    left cores are detached, since they are constants of this site visit.

    This is the general form. An earlier version propagated a per-context Gram
    forward instead, which is cheaper but assumes finitely many contexts -- fine
    for one-hot labels, useless for a context vector that never repeats. At
    c = 1 both reduce to ||A_k||_F^2.
    """
    E = H
    for i in range(k - 1, -1, -1):
        A = cores[i].detach()
        E = torch.matmul(torch.matmul(A, E), A.transpose(1, 2)).sum(0)
    return E


def _build_right_stack(cores, xb):
    """R_env(k) = contraction of sites k+1..L-1, for k = 0..L-2, one backward pass."""
    L = len(cores)
    N = xb.shape[0]
    with torch.no_grad():
        v = torch.ones(N, 1)
        ls = torch.zeros(N)
        vs, lss = [None] * (L - 1), [None] * (L - 1)
        for i in range(L - 1, 0, -1):
            A = cores[i]
            v = _gather_free_matmul(v, A, xb[:, i], transpose=True)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            ls = ls + torch.log(s.squeeze(1))
            vs[i - 1], lss[i - 1] = v, ls
    return vs, lss


def _build_left_stack(cores, xb, v0):
    """L_env(k) = contraction of sites 0..k-1, for k = 1..L-1, one forward pass."""
    L = len(cores)
    N = xb.shape[0]
    with torch.no_grad():
        v = v0
        ls = torch.zeros(N)
        vs, lss = [None] * L, [None] * L
        for i in range(0, L - 1):
            A = cores[i]
            v = _gather_free_matmul(v, A, xb[:, i])
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            ls = ls + torch.log(s.squeeze(1))
            vs[i + 1], lss[i + 1] = v, ls
    return vs, lss


def _train_site(A, xb, vb, k, L_env, L_ls, R_env, R_ls, cores, steps, lr, bs):
    """Adam micro-optimisation of one core.

    Z is per-sample: Z_n = v_n^T E_0 v_n, with E_0 obtained by propagating
    sum_x A[x] A[x]^T back through the left-canonical sites. At c = 1 the
    context vector is 1 and this is the ||A||_F^2 shortcut.
    """
    N = xb.shape[0]
    opt = torch.optim.Adam([A], lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        left, ls_l = L_env[idx], L_ls[idx]
        right, ls_r = R_env[idx], R_ls[idx]
        v = vb[idx]
        xk = xb[idx, k]
        t = _gather_free_matmul(left, A, xk)
        psi_local = (t * right).sum(dim=1)
        log_amp = ls_l + ls_r + torch.log(psi_local.abs() + 1e-30)
        H = torch.einsum("xij,xkj->ik", A, A)
        E0 = _left_partition(cores, k, H)
        logZ = torch.log(torch.einsum("bi,ij,bj->b", v, E0, v) + 1e-30)
        loss = (logZ - 2 * log_amp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def _shift_right(model, k, xb, L_env, L_ls):
    """Left-canonicalize core k, absorb into k+1, extend L_env to center k+1."""
    with torch.no_grad():
        A = model.cores[k].data.double()
        V, d_in, d_out = A.shape
        M = A.reshape(V * d_in, d_out)
        gram = M.T @ M
        S, Sinv, _, _ = _sym_sqrt(gram)
        C = (M @ Sinv).reshape(V, d_in, d_out)
        model.cores[k].data.copy_(C.float())
        nxt = model.cores[k + 1].data.double()
        model.cores[k + 1].data.copy_(torch.einsum("ij,xjk->xik", S, nxt).float())

        l_new = _gather_free_matmul(L_env, C.float(), xb[:, k])
        s = l_new.norm(dim=1, keepdim=True) + 1e-30
        l_new = l_new / s
        L_ls_new = L_ls + torch.log(s.squeeze(1))
    return l_new, L_ls_new


def _shift_left(model, k, xb, R_env, R_ls):
    """Right-canonicalize core k, absorb into k-1, extend R_env to center k-1."""
    with torch.no_grad():
        A = model.cores[k].data.double()
        gram = torch.einsum("xij,xkj->ik", A, A)
        S, Sinv, _, _ = _sym_sqrt(gram)
        C = torch.einsum("ij,xjk->xik", Sinv, A)
        model.cores[k].data.copy_(C.float())
        prev = model.cores[k - 1].data.double()
        model.cores[k - 1].data.copy_(torch.einsum("xij,jk->xik", prev, S).float())

        r_new = _gather_free_matmul(R_env, C.float(), xb[:, k], transpose=True)
        s = r_new.norm(dim=1, keepdim=True) + 1e-30
        r_new = r_new / s
        R_ls_new = R_ls + torch.log(s.squeeze(1))
    return r_new, R_ls_new


def _cosine_lr(sw: int, n_sweeps: int, lr: float,
              warmup_frac: float = 0.05, floor_frac: float = 0.05) -> float:
    """Peak `lr` linearly warmed up over the first `warmup_frac` of the run,
    then cosine-annealed down to `floor_frac * lr` -- never to a literal 0,
    which would leave the last sweeps unable to move at all.
    """
    if n_sweeps <= 1:
        return lr
    progress = sw / (n_sweeps - 1)
    if progress < warmup_frac:
        return lr * (progress / warmup_frac if warmup_frac > 0 else 1.0)
    decay = (progress - warmup_frac) / (1 - warmup_frac)
    cos = 0.5 * (1 + math.cos(math.pi * decay))
    return lr * (floor_frac + (1 - floor_frac) * cos)


def _mup_lr_scale(d_in: int, ref: int) -> float:
    """muP Adam scaling for a hidden layer: lr ~ 1/fan_in, anchored to the
    chain's designed interior bond dimension `ref` (= model.r) so plateau
    sites (d_in == ref) sit at scale 1 and only the entry (fan-in >> ref) and
    the taper (fan-in << ref) move. This is a stability correction, not an
    attention one: a wider contraction moves the site's output further per
    unit lr, so a fixed lr overdrives wide sites and underdrives narrow ones
    unless corrected. Untested here -- PLAN records the hypothesis, not a
    result.
    """
    return ref / max(d_in, 1)


def sweep_train(model: SweepChain, Xtr, Xte, n_sweeps: int, steps_per_site: int = 15,
                lr: float = 0.02, bs: int = 512, ctr=None, cte=None, log=print,
                mup: bool = False):
    """DMRG-style sweep training. Returns dict with per-sweep held-out bits and
    the final gauge residual -- report both, per the repo's discipline.

    `ctr`/`cte` are per-sample context indices, required when the chain has an
    entry width c > 1 and ignored otherwise. `lr` is the peak learning rate;
    each site visit runs its Adam micro-optimisation at a rate that warms up
    over the first 5% of sweeps and cosine-anneals down to 5% of `lr` by the
    last sweep (`_cosine_lr`), so late sweeps take smaller steps than early
    ones. `mup` additionally scales that rate per site by `_mup_lr_scale`.
    Neither has beaten a flat, unscaled `lr` yet at the one short budget
    measured -- see PLAN, "Schedule the sweep by rank".
    """
    r0 = model.residual()
    if r0 > 1e-4:
        raise AssertionError(f"chain is not in mixed-canonical gauge (residual={r0:.2e})")
    N = Xtr.shape[0]
    vtr = model.context_vectors(ctr, N)
    site_lr_scale = ([_mup_lr_scale(model.dims[k], model.r) for k in range(model.L)]
                     if mup else [1.0] * model.L)
    t0 = time.time()
    history = []
    for sw in range(n_sweeps):
        sw_lr = _cosine_lr(sw, n_sweeps, lr)
        # rightward: center 0 -> L-1
        R_stack, R_ls_stack = _build_right_stack(model.cores, Xtr)
        L_env, L_ls = vtr, torch.zeros(N)
        for k in range(model.L):
            R_env, R_ls = ((R_stack[k], R_ls_stack[k]) if k < model.L - 1
                           else (torch.ones(N, 1), torch.zeros(N)))
            _train_site(model.cores[k], Xtr, vtr, k, L_env, L_ls, R_env, R_ls,
                        model.cores, steps_per_site, sw_lr * site_lr_scale[k], bs)
            if k < model.L - 1:
                L_env, L_ls = _shift_right(model, k, Xtr, L_env, L_ls)
        model.center = model.L - 1

        # leftward: center L-1 -> 0
        L_stack, L_ls_stack = _build_left_stack(model.cores, Xtr, vtr)
        R_env, R_ls = torch.ones(N, 1), torch.zeros(N)
        for k in range(model.L - 1, -1, -1):
            L_env, L_ls = ((L_stack[k], L_ls_stack[k]) if k > 0
                           else (vtr, torch.zeros(N)))
            _train_site(model.cores[k], Xtr, vtr, k, L_env, L_ls, R_env, R_ls,
                        model.cores, steps_per_site, sw_lr * site_lr_scale[k], bs)
            if k > 0:
                R_env, R_ls = _shift_left(model, k, Xtr, R_env, R_ls)
        model.center = 0

        with torch.no_grad():
            nlls = [model.nll(Xte[i:i + 1024],
                              None if cte is None else cte[i:i + 1024])
                    for i in range(0, Xte.shape[0], 1024)]
            bits = float(torch.cat(nlls).mean() / math.log(2))
        res = model.residual()
        log(f"  sweep{sw} test={bits:.3f} bits residual={res:.2e} [{time.time() - t0:.0f}s]")
        if res > 1e-4:
            raise AssertionError(
                f"gauge residual drifted to {res:.2e} during sweep {sw}; "
                "the mixed-gauge Z is no longer trustworthy and neither is the loss")
        history.append({"sweep": sw, "test_bits": bits, "residual": res})

    return {"history": history, "test_bits": history[-1]["test_bits"],
            "residual": history[-1]["residual"], "secs": time.time() - t0,
            "params": sum(p.numel() for p in model.parameters())}
