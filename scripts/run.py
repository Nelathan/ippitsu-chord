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
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from ippitsu import baselines, data
from ippitsu.chain import CanonicalChain, FreeChain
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


def base(args):
    Xtr, Xte = get(args, 8)
    return [{"order": o, "bits": baselines.ngram_bits(Xtr, Xte, o, 256)}
            for o in [0, 1, 2, 3]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["depth", "rank", "lock-dof", "baselines"])
    p.add_argument("--words", required=True, help="newline-delimited word list")
    p.add_argument("--max-bytes", type=int, default=10)
    p.add_argument("--n-train", type=int, default=60000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    fn = {"depth": depth, "rank": rank, "lock-dof": lock_dof, "baselines": base}[a.experiment]
    res = fn(a)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
