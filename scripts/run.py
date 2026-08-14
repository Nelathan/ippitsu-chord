"""Experiment driver.

    uv run python scripts/run.py depth      --words data/de.txt
    uv run python scripts/run.py rank       --words data/de.txt
    uv run python scripts/run.py lock-dof   --words data/de.txt
    uv run python scripts/run.py baselines  --words data/de.txt

Every run prints the canonicality residual next to the bits. If they are not
both there, the number is not reportable.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from ippitsu import baselines, data
from ippitsu.chain import CanonicalChain, FreeChain
from ippitsu.gauge import canonicalize
from ippitsu.sweep import SweepChain, sweep_train
from ippitsu.train import train


def get(args, bits_per_symbol):
    words = data.load_words(args.words, args.max_bytes)
    X = data.encode(words, bits_per_symbol, args.max_bytes)
    return data.split(X, args.n_train, args.n_test)


def depth(args):
    """Alphabet size vs chain depth at roughly matched capacity. PLAN Q2."""
    out = []
    for k in [8, 4, 2, 1]:
        Xtr, Xte = get(args, k)
        V, L = 2 ** k, Xtr.shape[1]
        dims = data.legal_dims(L, args.r, V)
        m = CanonicalChain(dims, V, lock="full")
        print(f"[alphabet={V} depth={L} r={args.r}]")
        res = train(m, Xtr, Xte, args.epochs, lr=args.lr)
        out.append({"alphabet": V, "depth": L, **res})
    return out


def rank(args):
    out = []
    Xtr, Xte = get(args, 8)
    for r in [4, 8, 16, 32]:
        dims = data.legal_dims(Xtr.shape[1], r, 256)
        print(f"[canonical r={r}]")
        out.append({"r": r, "model": "canonical",
                    **train(CanonicalChain(dims, 256), Xtr, Xte, args.epochs, lr=args.lr)})
        print(f"[free r={r}]")
        out.append({"r": r, "model": "free",
                    **train(FreeChain(Xtr.shape[1], 256, r), Xtr, Xte, args.epochs, lr=args.lr)})
    return out


def lock_dof(args):
    """Does the orthogonal factor tying the two arms matter? PLAN Q5."""
    Xtr, Xte = get(args, 1)
    dims = data.legal_dims(Xtr.shape[1], args.r, 2)
    out = []
    for lock in ["full", "cs"]:
        print(f"[lock={lock}]")
        m = CanonicalChain(dims, 2, lock=lock)
        out.append({"lock": lock, **train(m, Xtr, Xte, args.epochs, lr=args.lr)})
    return out


def gauge(args):
    """Train a FreeChain, then canonicalize it exactly (no further training).

    Tests whether the measured canonical-vs-free gap is a training artifact:
    if canonical_test_bits matches free_test_bits, canonical form was never a
    worse representation, only a harder one to train into directly.
    """
    Xtr, Xte = get(args, 8)
    free = FreeChain(Xtr.shape[1], 256, args.r)
    print(f"[free r={args.r}]")
    t0 = time.time()
    res = train(free, Xtr, Xte, args.epochs, lr=args.lr)
    canon = canonicalize(free)
    with torch.no_grad():
        nlls = [canon.nll(Xte[k:k + 1024]) for k in range(0, Xte.shape[0], 1024)]
        canonical_bits = float(torch.cat(nlls).mean() / math.log(2))
    return {"r": args.r, "epochs": args.epochs,
            "free_test_bits": res["test_bits"], "canonical_test_bits": canonical_bits,
            "residual": canon.residual(), "secs": time.time() - t0}


def sweep_vs_sgd(args):
    """Matched-r comparison: end-to-end Adam (FreeChain) vs DMRG-style sweep
    training (SweepChain). PLAN Q2's suspect: is the measured cost of depth
    under SGD actually a cost of the optimiser, not the model? The sweep
    trainer is the literature's standard cure (Han et al. 2018); if it closes
    a gap SGD leaves open at the same r, that is evidence for the optimiser
    story. If it does not, that is evidence against it -- report either way.
    """
    V = 2 ** args.bits_per_symbol
    Xtr, Xte = get(args, args.bits_per_symbol)
    print(f"[free/SGD V={V} L={Xtr.shape[1]} r={args.r} epochs={args.epochs}]")
    free = FreeChain(Xtr.shape[1], V, args.r)
    sgd_res = train(free, Xtr, Xte, args.epochs, lr=args.lr)

    print(f"[sweep V={V} L={Xtr.shape[1]} r={args.r} sweeps={args.sweeps}]")
    sw = SweepChain(Xtr.shape[1], V, args.r)
    sweep_res = sweep_train(sw, Xtr, Xte, args.sweeps, lr=args.lr)

    return {"r": args.r, "alphabet": V, "depth": Xtr.shape[1],
            "sgd": {"epochs": args.epochs, "test_bits": sgd_res["test_bits"],
                     "secs": sgd_res["secs"], "params": sgd_res["params"]},
            "sweep": {"sweeps": args.sweeps, "test_bits": sweep_res["test_bits"],
                      "residual": sweep_res["residual"], "secs": sweep_res["secs"],
                      "params": sweep_res["params"], "history": sweep_res["history"]}}


def base(args):
    words = data.load_words(args.words, args.max_bytes)
    X = data.encode(words, 8, args.max_bytes)
    itr, ite = data.split_indices(X.shape[0], args.n_train, args.n_test)
    Xtr, Xte = X[itr], X[ite]
    out = [{"order": o, "bits": baselines.ngram_bits(Xtr, Xte, o, 256)}
           for o in [0, 1, 2, 3]]
    wtr = [words[i] for i in itr.tolist()]
    wte = [words[i] for i in ite.tolist()]
    out.append({"model": "word-unigram",
                "bits": baselines.word_unigram_bits(wtr, wte, args.max_bytes)})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["depth", "rank", "lock-dof", "baselines", "gauge",
                                          "sweep-vs-sgd"])
    p.add_argument("--words", required=True, help="newline-delimited word list")
    p.add_argument("--max-bytes", type=int, default=10)
    p.add_argument("--n-train", type=int, default=60000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--sweeps", type=int, default=5)
    p.add_argument("--bits-per-symbol", type=int, default=8,
                   help="sweep-vs-sgd only: 8=bytes, 1=the 80-step binary chain")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count())
    fn = {"depth": depth, "rank": rank, "lock-dof": lock_dof, "baselines": base,
          "gauge": gauge, "sweep-vs-sgd": sweep_vs_sgd}[a.experiment]
    res = fn(a)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
