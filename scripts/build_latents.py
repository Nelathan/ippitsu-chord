"""Harvest frozen LM hidden states as context for the chain head. PLAN Q7/Q9.

    uv run python scripts/build_latents.py --docs 260 --max-tokens 256

Takes LiquidAI/LFM2.5-230M-Base, runs it teacher-forced over documents from the
same corpus `build_wordlist.py` uses, and writes for every position: the final
hidden state (the vector its own output head consumes), the next token id, and
the bits that head spent on that token. Nothing is trained here and the LM is
never updated -- it is a frozen latent generator and a contender, not a ceiling.
Its own bits/token is beatable, because it never saw this corpus and we do.

Why the next TOKEN and not the next word. The vocabulary is 65536 = 2**16
exactly, so a token is sixteen bits and the chain is sixteen sites. It also
removes an ambiguity: a latent trained to predict the next subword may simply
not contain the rest of a word, so a poor result on whole words could not be
told apart from a channel that does not work. On tokens the latent is being
asked for precisely what it was trained to know.

Corners deliberately cut, so they are not later mistaken for design: documents
are truncated rather than windowed, the split is by document (test latents come
from documents never seen, which is the point), the corpus keeps Dutch and
Swedish although this model does not list them, and everything is float32 on
CPU because the numbers matter and the wall clock does not.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / ".." / "src"))

MODEL = "LiquidAI/LFM2.5-230M-Base"
OUT = HERE / ".." / "data" / "latents.pt"


def _bisect_tree(emb, small=32):
    """A balanced binary tree over the vocabulary, from the output embedding.

    The bit pattern of a token id is a path down a binary tree: sixteen bits,
    sixteen levels, 65536 leaves. Raw BPE ids make that tree arbitrary, which
    is why a low-rank chain cannot exploit it and why frequency-rank
    relabelling helps at all. This builds the tree so that sibling subtrees
    hold tokens the model already treats alike -- recursive bisection at the
    median of the top principal component, which is exactly balanced by
    construction and so yields a fixed-depth code.

    Returns the leaf order: `order[k]` is the token id at position k, so its
    rank in this ordering is the path to it. Tied embeddings mean this matrix
    is also the output head, i.e. precisely the geometry the softmax reads.

    The top component comes from `eigh` on the symmetric Gram, not from
    `torch.pca_lowrank`: the latter is randomised, which would make the whole
    ordering -- and therefore every bits/token number measured against it --
    irreproducible across runs. Whichever of the covariance (d x d) or the
    Gram (n x n) is smaller is the one formed, both exact. Eigenvector signs
    are arbitrary out of `eigh` and a flip would mirror the split, so the sign
    is pinned by the largest-magnitude component.
    """
    def top_direction(X):
        if X.shape[0] >= X.shape[1]:
            C = (X.t() @ X).double()
            w = torch.linalg.eigh(C)[1][:, -1]
        else:
            G = (X @ X.t()).double()
            u = torch.linalg.eigh(G)[1][:, -1]
            w = X.t().double() @ u
        w = w / w.norm()
        return (w * torch.sign(w[w.abs().argmax()])).float()

    def rec(idx):
        X = emb[idx] - emb[idx].mean(0, keepdim=True)
        if idx.numel() <= 2:
            return idx
        order = torch.argsort(X @ top_direction(X))
        if idx.numel() <= small:
            return idx[order]
        half = idx.numel() // 2
        return torch.cat([rec(idx[order[:half]]), rec(idx[order[half:]])])

    return rec(torch.arange(emb.shape[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--docs", type=int, default=260)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--test-docs", type=int, default=45)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from build_wordlist import load_rows

    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(a.seed)

    rows, _, _ = load_rows()
    g = torch.Generator().manual_seed(a.seed)
    order = torch.randperm(len(rows), generator=g)[: a.docs]
    texts = [rows[i][0] for i in order.tolist()]
    print(f"{len(texts)} documents sampled from {len(rows)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    model.eval()
    d = model.config.hidden_size
    V = model.config.vocab_size
    print(f"{a.model}: hidden_size={d} vocab_size={V}")
    if V & (V - 1):
        raise ValueError(f"vocab {V} is not a power of two; the binary chain assumes it is")

    emb = model.get_input_embeddings().weight.detach()
    tree_order = _bisect_tree(emb)
    print(f"tree ordering built over {tree_order.numel()} tokens")

    H, Y, B, D = [], [], [], []
    t0 = time.time()
    for n, text in enumerate(texts):
        ids = tok(text, return_tensors="pt", truncation=True,
                  max_length=a.max_tokens).input_ids
        if ids.shape[1] < 8:
            continue
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        h = out.hidden_states[-1][0, :-1]           # context for each next token
        y = ids[0, 1:]                              # the next token itself
        lp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
        bits = -lp.gather(1, y.unsqueeze(1)).squeeze(1) / torch.log(torch.tensor(2.0))
        H.append(h)
        Y.append(y)
        B.append(bits)
        D.append(torch.full((y.shape[0],), n, dtype=torch.long))
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(texts)} docs, {sum(x.shape[0] for x in Y)} positions "
                  f"[{time.time() - t0:.0f}s]")

    H = torch.cat(H); Y = torch.cat(Y); B = torch.cat(B); D = torch.cat(D)
    is_test = D >= (len(texts) - a.test_docs)
    print(f"{H.shape[0]} positions, {int(is_test.sum())} held out "
          f"(from {a.test_docs} unseen documents)")
    print(f"frozen LM own head: train {B[~is_test].mean():.3f} / "
          f"test {B[is_test].mean():.3f} bits per token")

    torch.save({"latents": H, "targets": Y, "lm_bits": B, "doc": D,
                "is_test": is_test, "model": a.model, "hidden_size": d,
                "tree_order": tree_order,
                "vocab_size": V, "max_tokens": a.max_tokens, "seed": a.seed}, OUT)
    meta = {"model": a.model, "hidden_size": d, "vocab_size": V,
            "n_documents": len(texts), "n_positions": int(H.shape[0]),
            "n_test_positions": int(is_test.sum()), "max_tokens": a.max_tokens,
            "lm_test_bits_per_token": float(B[is_test].mean()),
            "lm_train_bits_per_token": float(B[~is_test].mean()),
            "softmax_head_params": d * V, "seed": a.seed,
            "split": "by document; held-out latents come from unseen documents"}
    (HERE / ".." / "data" / "LATENTS.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT} and data/LATENTS.json")


if __name__ == "__main__":
    main()
