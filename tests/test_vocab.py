"""Checks for the vocabulary tree and the per-site profiles (src/ippitsu/vocab.py).

The profiles are entropies of a distribution, so they have exact identities to
satisfy: the per-site conditional entropies must sum to the joint entropy, and
the cut mutual information must vanish at both ends. Those identities are what
catch a degenerate split producing NaN -- which is the common case at deep
levels of a vocabulary tree, not an edge case, and which shipped once.
"""
import torch

from ippitsu.vocab import binary_entropy, bisect_tree, prefix_pyramid, site_profiles


def _random_dists(n, levels, seed=0, peaky=False):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 2 ** levels, generator=g)
    if peaky:
        z = z * 40.0          # forces near-certain splits, i.e. p -> 0 and 1
    return torch.softmax(z, dim=-1)


def test_binary_entropy_is_exact_at_the_ends():
    p = torch.tensor([0.0, 1.0, 0.5, 1e-30, 1 - 1e-7])
    h = binary_entropy(p)
    assert torch.isfinite(h).all(), h
    assert abs(float(h[0])) < 1e-12
    assert abs(float(h[1])) < 1e-12
    assert abs(float(h[2]) - 1.0) < 1e-12


def test_prefix_pyramid_conserves_mass():
    q = _random_dists(4, 6)
    P = prefix_pyramid(q, 6)
    for k in range(7):
        assert P[k].shape[1] == 2 ** k
        assert torch.allclose(P[k].sum(-1), torch.ones(4), atol=1e-5)


def test_site_entropies_sum_to_the_joint():
    """sum_k H(x_k | x_<k) == H(x) exactly -- the chain rule, per sample."""
    for peaky in [False, True]:
        q = _random_dists(8, 7, peaky=peaky).double()
        cond_H, _ = site_profiles(q, 7)
        joint = -(torch.special.xlogy(q, q)).sum() / torch.log(torch.tensor(2.0).double())
        assert torch.isfinite(cond_H).all(), f"peaky={peaky}: {cond_H}"
        assert abs(float(cond_H.sum()) - float(joint)) < 1e-6, f"peaky={peaky}"


def test_cut_mi_vanishes_at_both_ends_and_is_nonnegative():
    q = _random_dists(8, 7).double()
    _, cut_mi = site_profiles(q, 7)
    assert torch.isfinite(cut_mi).all()
    assert abs(float(cut_mi[0])) < 1e-6      # nothing to the left of the first cut
    assert abs(float(cut_mi[7])) < 1e-6      # nothing to the right of the last
    assert (cut_mi > -1e-6).all(), cut_mi


def test_peaky_distributions_do_not_produce_nan():
    """The failure that shipped: clamping to 1 - 1e-12 rounds to 1.0 in float32,
    so a near-certain split gave 0 * log2(0) = NaN from level 1 onward."""
    q = _random_dists(8, 8, peaky=True)
    cond_H, cut_mi = site_profiles(q, 8)
    assert torch.isfinite(cond_H).all(), cond_H
    assert torch.isfinite(cut_mi).all(), cut_mi


def test_bisect_tree_is_a_deterministic_permutation():
    g = torch.Generator().manual_seed(1)
    emb = torch.randn(256, 16, generator=g)
    a, b = bisect_tree(emb), bisect_tree(emb)
    assert torch.equal(a, b), "ordering must not depend on a random draw"
    assert torch.equal(torch.sort(a).values, torch.arange(256))
