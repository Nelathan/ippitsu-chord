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

from ippitsu.vocab import bisect_tree, site_profiles  # noqa: E402

MODEL = "LiquidAI/LFM2.5-230M-Base"
OUT = HERE / ".." / "data" / "latents.pt"


def bytes_per_token(tok, Y, D, mask):
    """Mean utf-8 bytes per target token, decoding each document's target
    stream whole. Per-token string lengths would miscount under byte-fallback
    BPE; decoded text re-encoded as utf-8 is the byte count that bits/byte is
    a rate over. The first token of each document is not a target and is not
    counted, on either side of the ratio."""
    total_bytes = total_tokens = 0
    for doc in D[mask].unique().tolist():
        ids = Y[mask & (D == doc)]
        total_bytes += len(tok.decode(ids.tolist()).encode("utf-8"))
        total_tokens += ids.numel()
    return total_bytes / total_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--docs", type=int, default=260)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--test-docs", type=int, default=45)
    p.add_argument("--profile-docs", type=int, default=40,
                   help="documents used for the per-site profiles (they need full "
                        "predictive distributions, which are not cheap to keep)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from build_wordlist import load_rows
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    tree_order = bisect_tree(emb)
    print(f"tree ordering built over {tree_order.numel()} tokens")

    L = V.bit_length() - 1
    condH = torch.zeros(L, dtype=torch.float64)
    cutmi = torch.zeros(L + 1, dtype=torch.float64)
    qbar = torch.zeros(V, dtype=torch.float64)
    npos = 0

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
        if n < a.profile_docs:
            with torch.no_grad():
                q = lp.exp()[:, tree_order].double()   # tree-code order
                c, m = site_profiles(q, L)
                condH += c
                cutmi += m
                qbar += q.sum(0)
                npos += q.shape[0]
        H.append(h)
        Y.append(y)
        B.append(bits)
        D.append(torch.full((y.shape[0],), n, dtype=torch.long))
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(texts)} docs, {sum(x.shape[0] for x in Y)} positions "
                  f"[{time.time() - t0:.0f}s]")

    condH /= npos
    cutmi /= npos
    qbar /= npos
    uncond_H, uncond_mi = site_profiles(qbar.unsqueeze(0), L)
    print(f"profile over {npos} positions from {a.profile_docs} documents")
    print("  site:            " + " ".join(f"{k:5d}" for k in range(L)))
    print("  H(x_k|x_<k,h):   " + " ".join(f"{v:5.2f}" for v in condH))
    print("  I(h;x_k|x_<k):   " + " ".join(f"{a_ - b_:5.2f}" for a_, b_ in zip(uncond_H, condH)))
    print("  cut MI | h:      " + " ".join(f"{v:5.2f}" for v in cutmi[1:L]))
    print("  cut MI, no ctx:  " + " ".join(f"{v:5.2f}" for v in uncond_mi[1:L]))

    H = torch.cat(H)
    Y = torch.cat(Y)
    B = torch.cat(B)
    D = torch.cat(D)
    is_test = D >= (len(texts) - a.test_docs)
    print(f"{H.shape[0]} positions, {int(is_test.sum())} held out "
          f"(from {a.test_docs} unseen documents)")
    print(f"frozen LM own head: train {B[~is_test].mean():.3f} / "
          f"test {B[is_test].mean():.3f} bits per token")
    bpt_test = bytes_per_token(tok, Y, D, is_test)
    bpt_train = bytes_per_token(tok, Y, D, ~is_test)
    print(f"bytes per token: train {bpt_train:.4f} / test {bpt_test:.4f} "
          f"(divide bits/token by this for bits/byte)")

    torch.save({"latents": H, "targets": Y, "lm_bits": B, "doc": D,
                "is_test": is_test, "model": a.model, "hidden_size": d,
                "tree_order": tree_order,
                "vocab_size": V, "max_tokens": a.max_tokens, "seed": a.seed}, OUT)
    meta = {"model": a.model, "hidden_size": d, "vocab_size": V,
            "n_documents": len(texts), "n_positions": int(H.shape[0]),
            "n_test_positions": int(is_test.sum()), "max_tokens": a.max_tokens,
            "lm_test_bits_per_token": float(B[is_test].mean()),
            "lm_train_bits_per_token": float(B[~is_test].mean()),
            "bytes_per_token_test": round(bpt_test, 4),
            "bytes_per_token_train": round(bpt_train, 4),
            "softmax_head_params": d * V, "seed": a.seed,
            "profile_positions": int(npos),
            "cond_entropy_per_site": [round(float(v), 4) for v in condH],
            "context_demand_per_site": [round(float(x - y), 4) for x, y in zip(uncond_H, condH)],
            "cut_mi_given_context": [round(float(v), 4) for v in cutmi],
            "cut_mi_no_context": [round(float(v), 4) for v in uncond_mi],
            "split": "by document; held-out latents come from unseen documents"}
    (HERE / ".." / "data" / "LATENTS.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT} and data/LATENTS.json")


if __name__ == "__main__":
    main()
