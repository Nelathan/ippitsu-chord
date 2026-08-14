"""Matrix-product chains as autoregressive joint models over a symbol chunk.

Two families:

  FreeChain      unconstrained real cores, p ~ psi^2, partition function obtained
                 by explicit contraction (cost V * r^3 per position).
  CanonicalChain right-canonical cores, sum_x A[x] A[x]^T = I, so Z == 1 exactly
                 and no contraction is needed at all.

The trade between them is measured, not settled: canonical form removes the
vocabulary-sized denominator but costs ~2 bits/word at r=8 on the byte alphabet.
Whether that gap closes, holds, or widens with r is open (PLAN, Q1).
"""
import math

import torch

from .ortho import canonical_residual, cayley, polar

__all__ = ["FreeChain", "CanonicalChain"]


class FreeChain(torch.nn.Module):
    """Born-machine MPS with an explicitly contracted normaliser.

    Z = sum over all symbol strings of psi^2, computed by propagating
    M <- sum_x A[x]^T M A[x]. Exact, but the V * r^3 per position is precisely
    the vocabulary-sized cost a real LM head is trying to escape.
    """

    def __init__(self, length: int, alphabet: int, r: int):
        super().__init__()
        self.L, self.V, self.r = length, alphabet, r
        eye = torch.eye(r).expand(length, alphabet, r, r)
        self.cores_raw = torch.nn.Parameter(
            eye + torch.randn(length, alphabet, r, r) * (0.5 / math.sqrt(r)))
        self.vl = torch.nn.Parameter(torch.randn(r) / math.sqrt(r))
        self.vr = torch.nn.Parameter(torch.randn(r) / math.sqrt(r))

    def nll(self, xb, cb=None):
        B = xb.shape[0]
        v = self.vl.expand(B, -1).contiguous()
        log_amp = torch.zeros(B)
        M = torch.outer(self.vl, self.vl)
        log_z = torch.zeros(())
        for i in range(self.L):
            A = self.cores_raw[i]
            v = torch.bmm(v.unsqueeze(1), A[xb[:, i]]).squeeze(1)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            log_amp = log_amp + torch.log(s.squeeze(1))
            M = torch.einsum("xik,xkl->il", torch.einsum("xji,jk->xik", A, M), A)
            sm = M.abs().max() + 1e-30
            M = M / sm
            log_z = log_z + torch.log(sm)
        amp = (v * self.vr).sum(1)
        log_p = 2 * log_amp + torch.log(amp * amp + 1e-30)
        log_Z = log_z + torch.log((self.vr @ M @ self.vr).clamp_min(1e-30))
        return log_Z - log_p


class CanonicalChain(torch.nn.Module):
    """Right-canonical MPS. Z == 1 identically; nothing to contract.

    dims: bond dimensions d[0..L-1]; use data.legal_dims to get a valid taper.
    lock: 'full' parameterises each lock as a point on St(V*d_out, d_in).
          'cs'   restricts square locks to O1 diag(cos) O2 / O1 diag(sin) O2,
                 i.e. drops the orthogonal factor tying the two arms' output
                 frames. Costs d^2 instead of 1.5 d^2 dof and, at V=2, ~10
                 bits/word. Kept because the restriction is instructive, not
                 because it is recommended.
    conditioning: optional context-dependent *orthogonal* rotation of the bond
          space, applied between locks. Orthogonality is what preserves Z == 1.
          Its measured effect so far is small, but that measurement is not yet
          trustworthy (PLAN, Q3).
    """

    def __init__(self, dims, alphabet: int, lock: str = "full",
                 cond_dim: int = 0, n_context: int = 32):
        super().__init__()
        if dims[-1] > alphabet:
            raise ValueError(f"final bond {dims[-1]} > alphabet {alphabet}: "
                             "no tight frame exists, Z != 1. Use data.legal_dims.")
        self.d, self.V, self.L, self.lock = dims, alphabet, len(dims), lock
        if lock == "cs" and alphabet != 2:
            raise ValueError("lock='cs' is defined for the binary alphabet only: "
                             "it is the cosine-sine split of a two-arm lock")
        self.square = [i for i in range(self.L - 1)
                       if lock == "cs" and dims[i] == dims[i + 1]]
        self.stief = [i for i in range(self.L - 1) if i not in self.square]
        self.raw = torch.nn.ParameterDict()
        for i in self.stief:
            self.raw[f"s{i}"] = torch.nn.Parameter(
                torch.randn(alphabet * dims[i + 1], dims[i])
                / math.sqrt(alphabet * dims[i + 1]))
        for i in self.square:
            n = dims[i]
            k = n * (n - 1) // 2
            self.raw[f"a{i}"] = torch.nn.Parameter(torch.randn(k) * 0.5)
            self.raw[f"b{i}"] = torch.nn.Parameter(torch.randn(k) * 0.5)
            self.raw[f"t{i}"] = torch.nn.Parameter(torch.zeros(n))
        self.exit_raw = torch.nn.Parameter(
            torch.randn(alphabet, dims[-1]) / math.sqrt(alphabet))
        vl = torch.randn(dims[0])
        self.vl = torch.nn.Parameter(vl / vl.norm())
        self.cond = cond_dim
        if cond_dim:
            self.emb = torch.nn.Embedding(n_context, cond_dim)
            # tall projections: (d(d-1)/2, cond_dim). Zero init => identity
            # rotation at step 0, so the conditioned model starts exactly at the
            # unconditioned one. Non-zero init destroys training.
            self.proj = torch.nn.ParameterList([
                torch.nn.Parameter(torch.zeros(dims[i + 1] * (dims[i + 1] - 1) // 2,
                                               cond_dim))
                for i in range(self.L - 1)])

    def core(self, i):
        """-> (V, d_in, d_out) with sum_x A[x] A[x]^T = I."""
        if i in self.square:
            n = self.d[i]
            O1 = cayley(self.raw[f"a{i}"], n)
            O2 = cayley(self.raw[f"b{i}"], n)
            a = torch.sigmoid(self.raw[f"t{i}"])
            c = torch.sqrt(a + 1e-9)
            s = torch.sqrt(1 - a + 1e-9)
            return torch.stack([O1 @ torch.diag(c) @ O2, O1 @ torch.diag(s) @ O2])
        Q = polar(self.raw[f"s{i}"])
        return Q.T.reshape(self.d[i], self.V, self.d[i + 1]).permute(1, 0, 2)

    def exit_core(self):
        return polar(self.exit_raw)

    def rotation(self, i, h):
        n = self.d[i + 1]
        idx = torch.tril_indices(n, n, -1)
        vals = h @ self.proj[i].T
        S = torch.zeros(h.shape[0], n, n)
        S[:, idx[0], idx[1]] = vals
        S = S - S.transpose(1, 2)
        identity = torch.eye(n).expand(h.shape[0], n, n)
        return torch.linalg.solve(identity - S / 2, identity + S / 2)

    def log_amplitude(self, xb, cb=None, collect=None):
        B = xb.shape[0]
        h = self.emb(cb) if self.cond else None
        v = (self.vl / self.vl.norm()).expand(B, -1).contiguous()
        logs = torch.zeros(B)
        for i in range(self.L - 1):
            v = torch.bmm(v.unsqueeze(1), self.core(i)[xb[:, i]]).squeeze(1)
            if self.cond:
                v = torch.bmm(v.unsqueeze(1), self.rotation(i, h)).squeeze(1)
            s = v.norm(dim=1, keepdim=True) + 1e-30
            v = v / s
            logs = logs + torch.log(s.squeeze(1))
            if collect is not None:
                collect.append(v.detach().clone())
        amp = (v * self.exit_core()[xb[:, -1]]).sum(1)
        return logs + torch.log(amp.abs() + 1e-30)

    def nll(self, xb, cb=None):
        return -2.0 * self.log_amplitude(xb, cb)

    def residual(self) -> float:
        """Canonicality invariant. Assert < 1e-4 before trusting any likelihood."""
        with torch.no_grad():
            worst = canonical_residual([self.core(i) for i in range(self.L - 1)])
            Q = self.exit_core()
            frame = torch.einsum("xi,xj->ij", Q, Q)
            worst = max(worst, float((frame - torch.eye(self.d[-1])).abs().max()))
        return worst

    def effective_rank(self, xb, cb=None):
        """Participation ratio of the state's singular values at each position.

        This is the 'flow' diagnostic: how many bond dimensions actually carry
        signal at each step. Reading it is what motivated tapering the bond
        profile (README, results).
        """
        col = []
        with torch.no_grad():
            self.log_amplitude(xb, cb, collect=col)
        out = []
        for St in col:
            sv = torch.linalg.svdvals(St)
            p = sv ** 2 / (sv ** 2).sum()
            out.append(round(float(torch.exp(-(p * torch.log(p + 1e-30)).sum())), 2))
        return out
