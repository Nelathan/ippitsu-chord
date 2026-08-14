"""The checks that separate real results from flattering ones.

Run these before believing any number this repo prints:
    uv run pytest -q
"""
import torch

from ippitsu.chain import CanonicalChain
from ippitsu.data import legal_dims
from ippitsu.ortho import cayley, muon_quintic, polar


def test_polar_converges():
    """Convergent NS reaches true orthogonality; Muon's quintic never does."""
    torch.manual_seed(0)
    for shape in [(32, 16), (2048, 8), (256, 16)]:
        M = torch.randn(*shape) / shape[0] ** 0.5
        Q = polar(M, steps=15)
        assert float((Q.T @ Q - torch.eye(shape[1])).abs().max()) < 1e-5
        B = muon_quintic(M, steps=40)
        assert float((B.T @ B - torch.eye(shape[1])).abs().max()) > 1e-2, \
            "muon_quintic unexpectedly converged -- check before using as retraction"


def test_cayley_exact():
    torch.manual_seed(0)
    for n in [4, 8, 16]:
        orthogonal = cayley(torch.randn(n * (n - 1) // 2), n)
        assert float((orthogonal.T @ orthogonal - torch.eye(n)).abs().max()) < 1e-5


def test_partition_function_is_one():
    """Brute force Z over the entire symbol space on a tiny instance.

    This is the only check that cannot be fooled. It is what exposed the
    unnormalised runs (see README, LESSONS).
    """
    torch.manual_seed(0)
    for lock, V in [("full", 4), ("cs", 2)]:
        L, r = 3, 3
        m = CanonicalChain(legal_dims(L, r, V), V, lock=lock)
        assert m.residual() < 1e-4
        allx = torch.tensor([[a, b, c] for a in range(V) for b in range(V)
                             for c in range(V)])
        with torch.no_grad():
            Z = float(torch.exp(2 * m.log_amplitude(allx)).sum())
        assert abs(Z - 1.0) < 1e-4, f"{lock}: Z = {Z}"


def test_cs_rejects_nonbinary():
    """The cosine-sine lock is a two-arm construction; larger alphabets must raise."""
    try:
        CanonicalChain(legal_dims(3, 3, 4), 4, lock="cs")
    except ValueError:
        return
    raise AssertionError("cs lock accepted a non-binary alphabet")


def test_illegal_exit_rejected():
    """A binary alphabet cannot support a 16-dim final bond; must raise."""
    try:
        CanonicalChain([16] * 5, 2)
    except ValueError:
        return
    raise AssertionError("illegal exit bond was accepted; Z would not be 1")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all checks passed")
