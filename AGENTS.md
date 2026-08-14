# AGENTS.md

Working notes for any coding agent operating in this repo.

## What this project is

Exploratory research into tensor-train chains as exactly-normalised autoregressive
heads. Named for 一筆 (one brush stroke) and the chord: a whole word emitted in one
motion, its parts sounded together rather than spread across the sequence. It is
not a library, not a product, and not a finished result. Read `README.md`
(especially LESSONS) and `PLAN.md` before proposing anything.

## Non-negotiable: the invariant discipline

This project has already produced one confidently-reported result that was
entirely an artifact. The safeguards that exist now are the whole reason any
number here is trustworthy.

Never report a likelihood without its canonicality residual or an explicit Z. A
`CanonicalChain` whose residual exceeds `1e-4` is unnormalised; its loss can be
driven arbitrarily low by inflating amplitudes. `ippitsu.train.train` raises
rather than train such a model; do not weaken that check.

The mixed-gauge shortcut `Z = ||A_center||_F^2` is valid only for an
unconditioned chain, entry width `c == 1`. With a context vector at the entry
the telescoping enters as `v v^T` rather than the identity and the shortcut is
wrong, silently and in the flattering direction; `sweep.py` contracts the
context Gram instead. Any new gauge shortcut gets re-derived for the setting it
is used in, not carried over.

Run `uv run pytest -q` before and after touching `ortho.py`, `chain.py`,
`gauge.py`, or `sweep.py`. The brute-force partition function, the POVM
identity at the entry bond, and the gauge-equivalence tests are the only checks
that cannot be fooled.

A conditioned result needs its control. A wider entry bond is extra parameters
as well as a channel, so report the shuffled-context arm at matched parameters
alongside it, and read the gain against a ceiling measured before the channel
existed, never against zero.

Keep the floors in view: the n-grams, and on the frequency-weighted corpus the
word-unigram table. A model beating them by a wide margin means suspect a bug
before celebrating. A number that cannot be true is a gift — sub-entropy
bits/word exposed the central bug. Prefer experiments that can fail loudly.

## Conventions

Bits per word, base 2, held out. Never report nats.

`r` is bond dimension, `V` alphabet, `L` chain length. A "lock" is one position
of the chain, i.e. its `(V, d_in, d_out)` core.

Bond dimensions come from `data.legal_dims`. Do not hand-write them: the exit
taper is a correctness constraint, not a tuning choice.

New experiments go in `scripts/run.py` as a named function, not as a new
top-level script.

History lives in LESSONS and in `results/measured.json` under validity flags,
never in the narrative. README and PLAN state only the current understanding;
a retracted reading becomes a lesson, not a strikethrough.

AGENTS, PLAN, and README are written in prose. No ordered lists, no bold slogan
headers on list items; markdown stays at headings, tables for data, and code
blocks. Formatting beyond that is token ballast.

## Environment

CPU only, no GPU. Runs are seconds to minutes; keep them that way. Background
jobs do not survive between tool calls in the environment this was developed in,
so run experiments in the foreground with an explicit timeout, sized to finish.

`scripts/run.py` gives torch all cores. Entries in `results/measured.json` from
before 2026-08 were single-threaded; numerics are unaffected, but wall-clock
timings across the two eras are not comparable.

## Style of collaboration expected

Say when a result invalidates an earlier one, plainly and immediately;
retracting is cheaper than compounding. Distinguish measured from argued;
`results/measured.json` carries a `valid` flag per entry, respect it. Do not
tidy away failures — LESSONS is load-bearing documentation. When something
looks like a clean win, name the check that would falsify it and run that check
first. Aurora in `optim.py` is a reconstruction, not the reference
implementation; do not report Aurora-vs-Adam conclusions as tests of Aurora.

## Things that are wrong in the obvious way

Muon's quintic Newton-Schulz is not a retraction; `ortho.muon_quintic` exists
only to keep that failure reproducible. QR is exact but its backward is
order-dependent and badly conditioned on tall matrices; it cost ~9 bits
relative to the convergent polar iteration. Parallel scan is a wall-clock
optimisation, not an optimisation-landscape one. Nonnegative cores make an MPS
exactly an HMM with `r` states — a much weaker model than the signed (Born)
parameterisation, and an entire early dead end.
