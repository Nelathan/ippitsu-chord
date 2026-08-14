"""The vocabulary as a binary tree, and the per-site profiles it induces.

A token id's bit pattern is a path down a binary tree over the vocabulary:
L bits, L levels, 2**L leaves. Raw BPE ids make that tree arbitrary, so a
low-rank chain has nothing to exploit; relabelling changes only which tokens
are siblings, never how much information the distribution holds. That makes
the ordering a free lever on required bond dimension, and `bisect_tree`
builds one from an embedding.

`site_profiles` then measures, per level, what a conditioned chain would
actually need there. Both quantities come from a frozen model's own
predictive distributions, so the profile can be measured before any chain
exists -- the same discipline as measuring a context ceiling before building
the channel.
"""
import torch

__all__ = ["bisect_tree", "site_profiles", "binary_entropy"]


def _top_direction(X):
    """Leading eigenvector of X^T X, via eigh on whichever Gram is smaller.

    Deliberately not `torch.pca_lowrank`, which is randomised: the ordering it
    produces would differ between runs, and so would every bits/token number
    measured against it. Signs out of `eigh` are arbitrary and a flip would
    mirror the split, so the sign is pinned by the largest-magnitude component.
    """
    if X.shape[0] >= X.shape[1]:
        w = torch.linalg.eigh((X.t() @ X).double())[1][:, -1]
    else:
        u = torch.linalg.eigh((X @ X.t()).double())[1][:, -1]
        w = X.t().double() @ u
    w = w / w.norm()
    return (w * torch.sign(w[w.abs().argmax()])).float()


def bisect_tree(emb, small: int = 32):
    """Balanced binary tree over a vocabulary, from its embedding.

    Recursive bisection at the median of the leading principal component:
    exactly balanced by construction, so the resulting code is fixed-depth,
    and tokens the model treats alike land in sibling subtrees. With tied
    embeddings this matrix is also the output head, i.e. exactly the geometry
    the softmax reads.

    Returns the leaf order: `order[k]` is the token id at position k, so a
    token's rank in this ordering is the path to it. Deterministic.
    """
    def rec(idx):
        X = emb[idx] - emb[idx].mean(0, keepdim=True)
        if idx.numel() <= 2:
            return idx
        order = torch.argsort(X @ _top_direction(X))
        if idx.numel() <= small:
            return idx[order]
        half = idx.numel() // 2
        return torch.cat([rec(idx[order[:half]]), rec(idx[order[half:]])])

    return rec(torch.arange(emb.shape[0]))


def binary_entropy(p):
    """H2(p) in bits, exact at p = 0 and p = 1.

    Not `-(p*log2(p) + (1-p)*log2(1-p))` with clamping: in float32 a clamp to
    1 - 1e-12 rounds to exactly 1.0, so a near-certain split yields
    0 * log2(0) = NaN. Deep levels of a vocabulary tree are full of
    near-certain splits, so this is the common case, not the edge case.
    `xlogy` is defined to be 0 there.
    """
    return -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)) / torch.log(
        torch.tensor(2.0, dtype=p.dtype))


def prefix_pyramid(q, levels: int):
    """P[k]: probabilities of the 2**k length-k prefixes, given P[levels] = q."""
    P = [None] * (levels + 1)
    P[levels] = q
    for k in range(levels - 1, -1, -1):
        P[k] = P[k + 1].reshape(q.shape[0], -1, 2).sum(-1)
    return P


def site_profiles(q, levels: int):
    """Per-site demands implied by a batch of predictive distributions.

    `q` holds probabilities in tree-code order, shape (n, 2**levels). Returns
    sums over the batch (divide by n):

      cond_H[k] = H(x_k | x_<k, h): entropy still left at level k once the
                  context and the path so far are known. What a sideload at
                  that site would have to supply.
      cut_mi[i] = I(x_<i ; x_>=i | h): what the prefix must tell the suffix
                  after context is accounted for. The bond's job under
                  sideloading, and a LOWER bound on the rank needed there --
                  never a sufficient one. Arbitrary labels can hold modest MI
                  across a cut and still need full rank, which is exactly how
                  raw BPE ids wanted r=256.
    """
    n = q.shape[0]
    P = prefix_pyramid(q, levels)
    cond_H = torch.zeros(levels, dtype=q.dtype)
    for k in range(levels):
        parent = P[k]
        left = P[k + 1][:, 0::2]
        share = torch.where(parent > 0, left / parent.clamp_min(1e-30),
                            torch.zeros_like(parent))
        cond_H[k] = (parent * binary_entropy(share)).sum()

    def ent(p):
        return -torch.special.xlogy(p, p).sum(-1) / torch.log(
            torch.tensor(2.0, dtype=p.dtype))

    H_joint = ent(q)
    cut_mi = torch.zeros(levels + 1, dtype=q.dtype)
    for i in range(levels + 1):
        suffix = q.reshape(n, 2 ** i, -1).sum(1)
        cut_mi[i] = (ent(P[i]) + ent(suffix) - H_joint).sum()
    return cond_H, cut_mi
