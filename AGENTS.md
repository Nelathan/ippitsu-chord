# AGENTS.md

Working notes for any coding agent operating in this repo.

## What this project is

Exploratory research into tensor-train chains as exactly-normalised autoregressive
heads. Named for 一筆 (one brush stroke) and the chord: a whole word emitted in one
motion, its parts sounded together rather than spread across the sequence. It is **not** a library, not a product, and not a finished result. Read
`README.md` (especially LESSONS) and `PLAN.md` before proposing anything.

## Non-negotiable: the invariant discipline

This project has already produced one confidently-reported result that was
entirely an artifact. The safeguards that exist now are the whole reason any
number here is trustworthy.

1. **Never report a likelihood without its canonicality residual.** A
   `CanonicalChain` whose residual exceeds `1e-4` is unnormalised; its loss can be
   driven arbitrarily low by inflating amplitudes. `ippitsu.train.train` raises rather
   than train such a model. Do not weaken that check.
2. **Run `uv run pytest -q` before and after touching `ortho.py` or
   `chain.py`.** The brute-force partition function test is the only check that
   cannot be fooled.
3. **Keep an n-gram floor in view.** If a model beats a trigram by a wide margin
   on this task, suspect a bug before celebrating.
4. **A number that cannot be true is a gift.** Sub-entropy bits/word exposed the
   central bug. Prefer experiments that can fail loudly.

## Conventions

- Bits per word, base 2, held out. Never report nats.
- `r` is bond dimension; `V` alphabet; `L` chain length. A "lock" is one position
  of the chain, i.e. its `(V, d_in, d_out)` core.
- Bond dimensions come from `data.legal_dims`. Do not hand-write them: the exit
  taper is a correctness constraint, not a tuning choice.
- New experiments go in `scripts/run.py` as a named function, not as a new
  top-level script.

## Environment

- Single CPU core, no GPU. Runs are seconds to minutes; keep them that way.
- Background jobs do not survive between tool calls in the environment this was
  developed in. Run experiments in the foreground with an explicit timeout, and
  size them to finish.
- `torch.set_num_threads(1)` is set in the driver.

## Style of collaboration expected

- Say when a result invalidates an earlier one, plainly and immediately. Retracting
  is cheaper than compounding.
- Distinguish "measured" from "argued". `results/measured.json` carries a
  `valid` flag per entry; respect it.
- Do not tidy away failures. LESSONS in the README is load-bearing documentation.
- When something looks like a clean win, name the check that would falsify it and
  run that check first.
- Aurora in `optim.py` is a reconstruction, not the reference implementation. Do
  not report Aurora-vs-Adam conclusions as if they were tests of Aurora.

## Things that are wrong in the obvious way

- Muon's quintic Newton-Schulz is not a retraction. `ortho.muon_quintic` exists
  only to keep that failure reproducible.
- QR is exact but its backward is order-dependent and badly conditioned on tall
  matrices; it cost ~9 bits relative to the convergent polar iteration.
- Parallel scan is a wall-clock optimisation, not an optimisation-landscape one.
- Nonnegative cores make an MPS exactly an HMM with `r` states. That is a much
  weaker model than the signed (Born) parameterisation, and explains an entire
  early dead end.
