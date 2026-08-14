"""Sweep-trained (DMRG-style) Born MPS.

Self-contained: does not import chain.py or ortho.py, only lifts the eigh
symmetric-square-root helper from gauge.py (`_sym_sqrt`, no gradient, exact).

Representation: cores A_i of shape (V, d_{i-1}, d_i) for i = 0..L-1 (0-indexed),
with open boundaries d_0 = d_L = 1 -- a plain vector-in, vector-out MPS, not the
trainable-boundary-vector convention chain.py uses. Interior dims taper from
both ends: d_i = min(r, V**i, V**(L-i)), i.e. full rank is never asked of a
bond too small to support it (mirrors data.legal_dims's reasoning, but derived
locally since chain.py's dims array does not include the boundary 1s this
convention needs). psi(x) = A_0[x_0] @ A_1[x_1] @ ... @ A_{L-1}[x_{L-1}], a
scalar.

Mixed-canonical gauge around an active site k: sites < k are left-canonical
(reshape A_i to (V*d_in, d_out); M^T M = I), sites > k are right-canonical
(sum_x A[x] A[x]^T = I, the chain.py/gauge.py convention). In that gauge

    Z = sum_x psi(x)^2 = ||A_k||_F^2

exactly, because every other site contracts to an identity against itself:
contracting a left-canonical core's bra and ket collapses to the identity on
its output bond, and symmetrically for a right-canonical core on its input
bond, so the whole chain telescopes down to the Frobenius norm of the one
core that carries no such constraint. Verified by brute-force enumeration in
tests/test_sweep.py, not just argued here.

Training is one Adam micro-optimisation of the active core at a time (a DMRG
"one-site" sweep, no direct two-site update / SVD truncation): minimise batch
NLL = mean[log Z - 2 log|psi(x)|] with psi(x) = l_x^T A_k[x_k] r_x, where l_x,
r_x are cached environments -- contractions of the already-canonical sites to
the left/right of k against the sample's own symbols. Per-sample environment
norms are tracked with running log-scales exactly as FreeChain.nll and
CanonicalChain.log_amplitude do, so an 80-deep contraction (if ever run; this
module is exercised only up to the byte-alphabet L=10 scale here) cannot
under/overflow float32.

Environments: the "just-visited" side of the sweep grows by one site per
shift, so it is updated incrementally (one batched matrix-vector product per
sample). The "not-yet-visited" side shrinks by one site per shift; that
direction cannot be built by extending the previous value (it would require
inverting a core), so it is precomputed once per half-sweep by a single
backward (or forward) pass over the untouched far side and consumed by
indexing -- still never recomputed from scratch inside the sweep.
"""
import math
import time

import torch

from .gauge import _sym_sqrt

__all__ = ["SweepChain", "sweep_train"]


def _taper(length: int, alphabet: int, r: int):
    """d_0 = d_L = 1, d_i = min(r, V**i, V**(L-i)) for 0 < i < L."""
    dims = [1]
    for i in range(1, length):
        dims.append(min(r, alphabet ** i, alphabet ** (length - i)))
    dims.append(1)
    return dims


class SweepChain(torch.nn.Module):
    """Born MPS trained one core at a time. See module docstring for the gauge."""

    def __init__(self, length: int, alphabet: int, r: int):
        super().__init__()
        self.L, self.V, self.r = length, alphabet, r
        self.dims = _taper(length, alphabet, r)
        cores = []
        for i in range(length):
            d_in, d_out = self.dims[i], self.dims[i + 1]
            cores.append(torch.randn(alphabet, d_in, d_out) / math.sqrt(max(d_in, 1)))
        self.cores = torch.nn.ParameterList([torch.nn.Parameter(c) for c in cores])
        self.center = 0
        self._right_canonicalize_all()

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

    def nll(self, xb, cb=None):
        """Full explicit contraction; independent of the cached-environment
        training path. Z uses the mixed-gauge shortcut ||A_center||_F^2, which
        is exact only if the model is actually in that gauge -- call
        .residual() to certify that before trusting this.
        """
        B = xb.shape[0]
        v = torch.ones(B, 1)
        log_amp = torch.zeros(B)
        for i in range(self.L):
            A = self.cores[i]
            v = torch.bmm(v.unsqueeze(1), A[xb[:, i]]).squeeze(1)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            log_amp = log_amp + torch.log(s.squeeze(1))
        amp = v.squeeze(1)
        log_p_unnorm = 2 * log_amp + torch.log(amp * amp + 1e-30)
        with torch.no_grad():
            logZ = torch.log((self.cores[self.center] ** 2).sum() + 1e-30)
        return logZ - log_p_unnorm

    def residual(self) -> float:
        """max deviation from the claimed mixed-canonical gauge around center.

        Sites left of center must be left-canonical (sum_x A[x]^T A[x] = I on
        the out bond); sites right of center must be right-canonical (sum_x
        A[x] A[x]^T = I on the in bond, chain.py's convention). Assert < 1e-4
        before trusting Z = ||A_center||_F^2.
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
            v = torch.bmm(A[xb[:, i]], v.unsqueeze(2)).squeeze(2)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            ls = ls + torch.log(s.squeeze(1))
            vs[i - 1], lss[i - 1] = v, ls
    return vs, lss


def _build_left_stack(cores, xb):
    """L_env(k) = contraction of sites 0..k-1, for k = 1..L-1, one forward pass."""
    L = len(cores)
    N = xb.shape[0]
    with torch.no_grad():
        v = torch.ones(N, 1)
        ls = torch.zeros(N)
        vs, lss = [None] * L, [None] * L
        for i in range(0, L - 1):
            A = cores[i]
            v = torch.bmm(v.unsqueeze(1), A[xb[:, i]]).squeeze(1)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            ls = ls + torch.log(s.squeeze(1))
            vs[i + 1], lss[i + 1] = v, ls
    return vs, lss


def _train_site(A, xb, k, L_env, L_ls, R_env, R_ls, steps, lr, bs):
    N = xb.shape[0]
    opt = torch.optim.Adam([A], lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        l, ls_l = L_env[idx], L_ls[idx]
        r, ls_r = R_env[idx], R_ls[idx]
        xk = xb[idx, k]
        t = torch.bmm(l.unsqueeze(1), A[xk]).squeeze(1)
        psi_local = (t * r).sum(dim=1)
        log_amp = ls_l + ls_r + torch.log(psi_local.abs() + 1e-30)
        logZ = torch.log((A ** 2).sum() + 1e-30)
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

        Csel = C[xb[:, k]].float()
        l_new = torch.bmm(L_env.unsqueeze(1), Csel).squeeze(1)
        s = l_new.norm(dim=1, keepdim=True) + 1e-30
        l_new = l_new / s
        L_ls_new = L_ls + torch.log(s.squeeze(1))
    return l_new, L_ls_new


def _shift_left(model, k, xb, R_env, R_ls):
    """Right-canonicalize core k, absorb into k-1, extend R_env to center k-1."""
    with torch.no_grad():
        A = model.cores[k].data.double()
        V, d_in, d_out = A.shape
        gram = torch.einsum("xij,xkj->ik", A, A)
        S, Sinv, _, _ = _sym_sqrt(gram)
        C = torch.einsum("ij,xjk->xik", Sinv, A)
        model.cores[k].data.copy_(C.float())
        prev = model.cores[k - 1].data.double()
        model.cores[k - 1].data.copy_(torch.einsum("xij,jk->xik", prev, S).float())

        Csel = C[xb[:, k]].float()
        r_new = torch.bmm(Csel, R_env.unsqueeze(2)).squeeze(2)
        s = r_new.norm(dim=1, keepdim=True) + 1e-30
        r_new = r_new / s
        R_ls_new = R_ls + torch.log(s.squeeze(1))
    return r_new, R_ls_new


def sweep_train(model: SweepChain, Xtr, Xte, n_sweeps: int, steps_per_site: int = 15,
                 lr: float = 0.01, bs: int = 512, log=print):
    """DMRG-style sweep training. Returns dict with per-sweep held-out bits and
    the final gauge residual -- report both, per the repo's discipline.
    """
    r0 = model.residual()
    if r0 > 1e-4:
        raise AssertionError(f"chain is not in mixed-canonical gauge (residual={r0:.2e})")
    N = Xtr.shape[0]
    t0 = time.time()
    history = []
    for sw in range(n_sweeps):
        # rightward: center 0 -> L-1
        R_stack, R_ls_stack = _build_right_stack(model.cores, Xtr)
        L_env, L_ls = torch.ones(N, 1), torch.zeros(N)
        for k in range(model.L):
            R_env, R_ls = ((R_stack[k], R_ls_stack[k]) if k < model.L - 1
                            else (torch.ones(N, 1), torch.zeros(N)))
            _train_site(model.cores[k], Xtr, k, L_env, L_ls, R_env, R_ls,
                        steps_per_site, lr, bs)
            if k < model.L - 1:
                L_env, L_ls = _shift_right(model, k, Xtr, L_env, L_ls)
        model.center = model.L - 1

        # leftward: center L-1 -> 0
        L_stack, L_ls_stack = _build_left_stack(model.cores, Xtr)
        R_env, R_ls = torch.ones(N, 1), torch.zeros(N)
        for k in range(model.L - 1, -1, -1):
            L_env, L_ls = ((L_stack[k], L_ls_stack[k]) if k > 0
                            else (torch.ones(N, 1), torch.zeros(N)))
            _train_site(model.cores[k], Xtr, k, L_env, L_ls, R_env, R_ls,
                        steps_per_site, lr, bs)
            if k > 0:
                R_env, R_ls = _shift_left(model, k, Xtr, R_env, R_ls)
        model.center = 0

        with torch.no_grad():
            nlls = [model.nll(Xte[i:i + 1024]) for i in range(0, Xte.shape[0], 1024)]
            bits = float(torch.cat(nlls).mean() / math.log(2))
        res = model.residual()
        log(f"  sweep{sw} test={bits:.3f} bits residual={res:.2e} [{time.time() - t0:.0f}s]")
        if res > 1e-4:
            raise AssertionError(
                f"gauge residual drifted to {res:.2e} during sweep {sw}; "
                "Z = ||A_center||_F^2 is no longer trustworthy and neither is the loss")
        history.append({"sweep": sw, "test_bits": bits, "residual": res})

    return {"history": history, "test_bits": history[-1]["test_bits"],
            "residual": history[-1]["residual"], "secs": time.time() - t0,
            "params": sum(p.numel() for p in model.parameters())}
