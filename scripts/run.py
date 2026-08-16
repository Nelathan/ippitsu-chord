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
from collections import Counter, defaultdict
from pathlib import Path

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


def load_words_langs(args):
    """Words and their source-document language, kept in alignment.

    `data.load_words` filters and so would desynchronise the two files; the
    filtering has to happen on pairs.
    """
    path = Path(args.words)
    lang_path = Path(args.langs) if args.langs else path.with_suffix(".lang.txt")
    words = path.read_text(encoding="utf-8").splitlines()
    langs = lang_path.read_text(encoding="utf-8").splitlines()
    if len(words) != len(langs):
        raise ValueError(f"{path} has {len(words)} lines, {lang_path} has {len(langs)}")
    pairs = [(w.strip(), c.strip()) for w, c in zip(words, langs)]
    pairs = [(w, c) for w, c in pairs if w and len(w.encode("utf-8")) <= args.max_bytes]
    return [w for w, _ in pairs], [c for _, c in pairs]


def _balanced_indices(langs, per_lang, seed=0):
    """Equal occurrences per language, sampled without replacement."""
    by_lang = defaultdict(list)
    for i, c in enumerate(langs):
        by_lang[c].append(i)
    g = torch.Generator().manual_seed(seed)
    picked = []
    for c in sorted(by_lang):
        idx = torch.tensor(by_lang[c])
        perm = torch.randperm(len(idx), generator=g)[:per_lang]
        picked.append(idx[perm])
    out = torch.cat(picked)
    return out[torch.randperm(len(out), generator=g)]


def _plugin_mi(words, langs):
    """Plug-in estimate of I(word; language) in bits. Biased upward when the
    type count approaches the sample size -- read it as a generous ceiling."""
    n = len(words)
    joint = Counter(zip(words, langs))
    pw, pl = Counter(words), Counter(langs)
    mi = 0.0
    for (w, c), k in joint.items():
        mi += (k / n) * math.log2((k * n) / (pw[w] * pl[c]))
    return mi


def context_ceiling(args):
    """What is language identity worth, at most? The ceiling for PLAN Q3.

    A conditioning channel cannot deliver more than the context carries. This
    measures that budget two ways -- the plug-in mutual information, and the
    bits a word-unigram table actually saves when it is allowed to know the
    language -- on the natural corpus and on a language-balanced sample. Any
    conditioned chain is then read against this number, not against zero.
    """
    words, langs = load_words_langs(args)
    n_need = args.n_train + args.n_test
    out = []

    for regime in ["natural", "balanced"]:
        if regime == "natural":
            sel = data.split_indices(len(words), args.n_train, args.n_test, args.seed)
            itr, ite = sel
        else:
            per_lang = n_need // len(set(langs))
            idx = _balanced_indices(langs, per_lang, args.seed)
            itr, ite = idx[:args.n_train], idx[args.n_train:n_need]
        wtr = [words[i] for i in itr.tolist()]
        wte = [words[i] for i in ite.tolist()]
        ctr = [langs[i] for i in itr.tolist()]
        cte = [langs[i] for i in ite.tolist()]

        pooled = baselines.word_unigram_bits(wtr, wte, args.max_bytes)

        total, per_lang_bits = 0.0, {}
        for c in sorted(set(cte)):
            sub_tr = [w for w, cc in zip(wtr, ctr) if cc == c]
            sub_te = [w for w, cc in zip(wte, cte) if cc == c]
            if not sub_tr or not sub_te:
                continue
            b = baselines.word_unigram_bits(sub_tr, sub_te, args.max_bytes)
            per_lang_bits[c] = {"bits": round(b, 3), "n_train": len(sub_tr),
                                "n_test": len(sub_te)}
            total += b * len(sub_te)
        conditioned = total / len(wte)

        out.append({
            "regime": regime,
            "train_language_mix": dict(sorted(Counter(ctr).items())),
            "plugin_mi_bits": round(_plugin_mi(wtr, ctr), 4),
            "pooled_table_bits": round(pooled, 3),
            "per_language_table_bits": round(conditioned, 3),
            "table_gain_bits": round(pooled - conditioned, 3),
            "per_language": per_lang_bits,
        })
        print(f"[{regime}] pooled {pooled:.3f} -> per-language {conditioned:.3f} "
              f"(gain {pooled - conditioned:.3f}), plug-in MI "
              f"{out[-1]['plugin_mi_bits']:.3f}")
    return out


def context_staircase(args):
    """Does context reach the chain through the entry bond at all? PLAN Q3.

    Entry width c=1 is the unconditioned control; at c=8 the one-hot language
    code is itself the boundary vector, so no learned interface exists to
    confound the reading. Gains are read against the ceiling measured by
    `context-ceiling` on the same balanced split (1.86 to 2.62 bits), and
    against the Holevo cap of log2(c) bits that the entry bond imposes.
    """
    words, langs = load_words_langs(args)
    n_need = args.n_train + args.n_test
    codes = sorted(set(langs))
    idx = _balanced_indices(langs, n_need // len(codes), args.seed)
    words = [words[i] for i in idx.tolist()]
    langs = [codes.index(langs[i]) for i in idx.tolist()]

    X = data.encode(words, args.bits_per_symbol, args.max_bytes)
    C = torch.tensor(langs, dtype=torch.long)
    Xtr, Xte = X[:args.n_train], X[args.n_train:n_need]
    Ctr, Cte = C[:args.n_train], C[args.n_train:n_need]
    V, L = 2 ** args.bits_per_symbol, X.shape[1]

    wtr = [words[i] for i in range(args.n_train)]
    wte = [words[i] for i in range(args.n_train, n_need)]
    table = baselines.word_unigram_bits(wtr, wte, args.max_bytes)
    print(f"[pooled word-unigram table on this split] {table:.3f} bits")

    out, ref = [], None
    plan = [(int(v), False) for v in args.entries.split(",")]
    if args.control:
        # Same architecture, same parameter count, context destroyed. A wider
        # entry bond is extra capacity as well as a channel; without this arm
        # the gain cannot be attributed to the context rather than the cores.
        plan += [(int(v), True) for v in args.entries.split(",") if int(v) > 1]
    for c, shuffled in plan:
        tag = f"c={c}" + (" (shuffled context)" if shuffled else "")
        print(f"[entry {tag} V={V} L={L} r={args.r}]")
        g = torch.Generator().manual_seed(args.seed + 1)
        ctr_c = Ctr[torch.randperm(len(Ctr), generator=g)] if shuffled else Ctr
        cte_c = Cte[torch.randperm(len(Cte), generator=g)] if shuffled else Cte
        torch.manual_seed(args.seed)
        m = SweepChain(L, V, args.r, entry=c)
        res = sweep_train(m, Xtr, Xte, args.sweeps, lr=args.lr,
                          ctr=None if c == 1 else ctr_c,
                          cte=None if c == 1 else cte_c)
        if ref is None:
            ref = res["test_bits"]
        out.append({"entry": c, "shuffled_context": shuffled,
                    "bits": res["test_bits"],
                    "gain_vs_unconditioned": round(ref - res["test_bits"], 3),
                    "holevo_cap_bits": math.log2(c),
                    "params": res["params"], "residual": res["residual"],
                    "secs": res["secs"], "history": res["history"],
                    "pooled_table_bits": round(table, 3)})
        print(f"  -> {res['test_bits']:.3f} bits, gain {ref - res['test_bits']:+.3f} "
              f"(cap {math.log2(c):.2f})")
    return out


def token_head(args):
    """The chain as an actual LM head: spell out the next token from a frozen
    latent. PLAN Q9, and the first test of the denominator claim.

    Target is the next token as log2(V) bits, so the latent is asked for
    exactly what it was trained to know and the comparison against the model's
    own softmax is like for like. The frozen head's bits/token is a contender,
    not a ceiling -- it never saw this corpus and the chain does, so beating it
    is allowed and would not by itself mean anything about the denominator.
    """
    blob = torch.load(Path(args.words), weights_only=True)
    Hs, Y, lm_bits, te = (blob["latents"], blob["targets"],
                          blob["lm_bits"], blob["is_test"])
    V, d = blob["vocab_size"], blob["hidden_size"]
    L = V.bit_length() - 1
    # The bit pattern of a token id is a path down a binary tree over the
    # vocabulary: L bits, L levels, V leaves. Raw BPE ids make that tree
    # arbitrary, which a low-rank chain cannot exploit. Both relabellings are
    # bijections on [0, V), so neither adds nor removes information -- they
    # only change which tokens end up as siblings. This is MDM-Prime-v2's
    # index shuffling and PLAN's "Ordering" lead by another name.
    if args.order != "raw":
        if args.order == "freq":
            order = torch.argsort(torch.bincount(Y[~te], minlength=V),
                                  descending=True)
        else:
            order = blob["tree_order"]
        rank = torch.empty(V, dtype=torch.long)
        rank[order] = torch.arange(V)
        Y = rank[Y]
    bits = torch.stack([(Y >> (L - 1 - j)) & 1 for j in range(L)], dim=1).long()
    Xtr, Xte = bits[~te], bits[te]
    Htr, Hte = Hs[~te], Hs[te]
    lm_test = float(lm_bits[te].mean())
    print(f"[{blob['model']}] d={d} V={V} L={L} "
          f"train={int((~te).sum())} test={int(te.sum())}")
    print(f"[frozen LM own head] {lm_test:.3f} bits/token, "
          f"{d * V / 1e6:.1f}M params in the head")

    mu = torch.zeros(1, d) if args.raw_latent else Htr.mean(0, keepdim=True)
    if args.raw_latent:
        # A fixed rotation is absorbable into the first core, so PCA at c = d is
        # a no-op up to reparameterisation. Centring is NOT absorbable -- it is
        # affine -- and removing the dominant common direction of an LLM latent
        # before projecting to the sphere is a real, unjustified intervention.
        Vt = torch.eye(d)
    else:
        _, _, Vt = torch.linalg.svd(Htr - mu, full_matrices=False)

    out = []
    plan = [(int(v), False) for v in args.entries.split(",")]
    if args.control:
        plan += [(int(v), True) for v in args.entries.split(",") if int(v) > 1]
    for c, shuffled in plan:
        if c == 1:
            ctr = cte = None
        else:
            # fixed PCA projection, computed on train latents only and frozen:
            # not a learned interface, and c = d is the design -- this is a
            # compute compromise, recorded as one.
            P = Vt[:c].T
            ctr, cte = (Htr - mu) @ P, (Hte - mu) @ P
            if shuffled:
                g = torch.Generator().manual_seed(args.seed + 1)
                ctr = ctr[torch.randperm(ctr.shape[0], generator=g)]
                cte = cte[torch.randperm(cte.shape[0], generator=g)]
            if args.magnitude:
                # The boundary vector is unit-normalised, which discards
                # ||h||. Appending ||h|| itself would cancel in the
                # normalisation ([h, ||h||] normalises to [h-hat, 1]/sqrt(2)
                # for every h); appending a constant does not -- the last
                # coordinate becomes beta / sqrt(||h||^2 + beta^2), a monotone
                # encoding of the norm. beta is the mean train norm, so the
                # coordinate is well-scaled and computed from train only.
                beta = ctr.norm(dim=1).mean()
                ctr = torch.cat([ctr, beta.expand(ctr.shape[0], 1)], dim=1)
                cte = torch.cat([cte, beta.expand(cte.shape[0], 1)], dim=1)
        entry = c if ctr is None else ctr.shape[1]
        tag = f"c={entry}" + (" (shuffled latents)" if shuffled else "")
        print(f"[chain {tag} r={args.r} order={args.order}]")
        torch.manual_seed(args.seed)
        m = SweepChain(L, 2, args.r, entry=entry)
        res = sweep_train(m, Xtr, Xte, args.sweeps, lr=args.lr,
                          steps_per_site=args.steps_per_site, ctr=ctr, cte=cte,
                          mup=args.mup)
        out.append({"entry": entry, "shuffled_latents": shuffled,
                    "order": args.order, "magnitude": args.magnitude,
                    "bits_per_token": res["test_bits"],
                    "lm_head_bits_per_token": round(lm_test, 3),
                    "chain_params": res["params"], "softmax_head_params": d * V,
                    "param_ratio": round(d * V / res["params"], 1),
                    "residual": res["residual"], "secs": res["secs"],
                    "history": res["history"]})
        print(f"  -> {res['test_bits']:.3f} bits/token vs LM {lm_test:.3f}; "
              f"{res['params'] / 1e6:.2f}M params vs {d * V / 1e6:.1f}M "
              f"({d * V / res['params']:.0f}x)")
    return out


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
                                          "sweep-vs-sgd", "context-ceiling", "context-staircase",
                                          "token-head"])
    p.add_argument("--words", required=True, help="newline-delimited word list")
    p.add_argument("--langs", default=None,
                   help="per-occurrence language codes; defaults to <words>.lang.txt")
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
    p.add_argument("--steps-per-site", type=int, default=15)
    p.add_argument("--mup", action="store_true",
                   help="token-head only: scale per-site lr by 1/fan_in "
                        "(see sweep._mup_lr_scale)")
    p.add_argument("--raw-latent", action="store_true",
                   help="token-head only: no centring, no PCA; just normalise")
    p.add_argument("--magnitude", action="store_true",
                   help="token-head only: append a constant coordinate before "
                        "normalising, so the boundary vector encodes ||h|| "
                        "instead of discarding it")
    p.add_argument("--order", default="raw", choices=["raw", "freq", "tree"],
                   help="token-head only: vocabulary ordering, i.e. which binary "
                        "tree the chain walks (raw BPE, frequency rank, or the "
                        "embedding-bisection tree built in build_latents.py)")
    p.add_argument("--control", action="store_true",
                   help="context-staircase only: add shuffled-context arms at matched params")
    p.add_argument("--entries", default="1,8",
                   help="context-staircase only: comma-separated entry bond widths")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count())
    fn = {"depth": depth, "rank": rank, "lock-dof": lock_dof, "baselines": base,
          "gauge": gauge, "sweep-vs-sgd": sweep_vs_sgd,
          "context-ceiling": context_ceiling,
          "context-staircase": context_staircase,
          "token-head": token_head}[a.experiment]
    res = fn(a)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
