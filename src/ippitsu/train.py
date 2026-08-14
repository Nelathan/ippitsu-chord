"""Training loop shared by every experiment.

One rule, learned the hard way: assert canonicality before the first step and
report it alongside the result. A likelihood from a chain whose residual is 0.4
is not a likelihood.
"""
import math
import time

import torch

from .chain import CanonicalChain
from .optim import aurora_

__all__ = ["train"]


def train(model, Xtr, Xte, epochs, lr=0.01, bs=512, optimiser="adam",
          Ctr=None, Cte=None, cond_lr_scale=0.02, log=print):
    """Returns dict with held-out bits/word and the canonicality residual.

    cond_lr_scale: the rotation generators need a far smaller step than the
    cores. Adam's per-coordinate step is scale-free, so a shared lr moves 3840
    generator entries by ~lr each and blows the rotations up immediately. This
    multiplier is a crutch, not a finding -- it also means the conditioning
    experiments have not had a fair test.
    """
    residual = model.residual() if isinstance(model, CanonicalChain) else None
    if residual is not None and residual > 1e-4:
        raise AssertionError(f"chain is not canonical (residual={residual:.2e}); "
                             "Z != 1 and any likelihood below is meaningless")
    named = list(model.named_parameters())
    def is_cond(name):
        return name.startswith(("proj", "emb"))

    if optimiser == "adam":
        opt = torch.optim.Adam([
            {"params": [p for n, p in named if not is_cond(n)], "lr": lr},
            {"params": [p for n, p in named if is_cond(n)], "lr": lr * cond_lr_scale},
        ])
        step_fn = None
    else:
        mats = [(n, p) for n, p in named
                if p.dim() == 2 and p.shape[0] > p.shape[1] and not n.startswith("emb")]
        rest = [p for n, p in named if (n, p) not in mats]
        bufs = {id(p): torch.zeros_like(p) for _, p in mats}
        opt = torch.optim.Adam(rest, lr=lr)
        step_fn = (mats, bufs)

    n_steps = epochs * (Xtr.shape[0] // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps) if step_fn is None else None
    t0, step, bits = time.time(), 0, float("nan")
    for ep in range(epochs):
        perm = torch.randperm(Xtr.shape[0])
        for j in range(0, Xtr.shape[0] - bs + 1, bs):
            idx = perm[j:j + bs]
            loss = model.nll(Xtr[idx], Ctr[idx] if Ctr is not None else None).mean()
            opt.zero_grad()
            if step_fn:
                for _, p in step_fn[0]:
                    p.grad = None
            loss.backward()
            if step_fn:
                cur = lr * 0.5 * (1 + math.cos(math.pi * step / n_steps))
                with torch.no_grad():
                    for n, p in step_fn[0]:
                        scale = cond_lr_scale if n.startswith("proj") else 1.0
                        aurora_(p, p.grad, step_fn[1][id(p)], eta=cur * scale)
                opt.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            step += 1
        with torch.no_grad():
            nlls = [model.nll(Xte[k:k + 1024],
                              Cte[k:k + 1024] if Cte is not None else None)
                    for k in range(0, Xte.shape[0], 1024)]
            bits = float(torch.cat(nlls).mean() / math.log(2))
        log(f"  ep{ep} test={bits:.2f} bits [{time.time() - t0:.0f}s]")
    return {"test_bits": bits, "residual": residual, "secs": time.time() - t0,
            "params": sum(p.numel() for p in model.parameters())}
