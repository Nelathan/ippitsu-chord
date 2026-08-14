# IppitsuChord — 一筆

Tensor-train (matrix product state) chains as **exactly normalised** autoregressive
heads over a chunk of symbols.

一筆 (*ippitsu*) is one stroke of the brush. 一筆書き — one-stroke drawing — is also
the Japanese name for an Eulerian path: a route that crosses every edge exactly
once without lifting the pen. A *chord* is what you get when the notes sound
together instead of in sequence, and what a straight line does across an arc.

That is the claim in two words. A whole word emitted in one unbroken motion, its
parts struck simultaneously rather than spelled out across time.

**Status: exploration.** The border of the puzzle is built and a few core pieces
are placed. Most of the middle is missing. Nothing below is a settled result, and
at least one confident conclusion has already been retracted (see LESSONS).

## Where it sits

MDM-Prime's real move was breaking the atom: a token stops being indivisible and
becomes a set of parts, so a model can hold partial knowledge about it. The cost
was that the parts had to become *time* — roughly 16 sequence positions per token —
because the sequence was the only place to put them. That is the arpeggio.

This project asks whether the parts can stay inside the position. One hidden
state, one contraction, the whole composite emitted correlated and exactly
normalised. Structure held in depth within a moment rather than length across
moments.

The ceiling on how much internal structure can be held is a rank — which is to
say, a number of simultaneous voices.

## The question

A softmax head over vocabulary `V` costs a `d x V` matmul and a sum over `V`
logits. A tensor-train chain represents a joint over a *chunk* of symbols as a
product of small cores, and its partition function is obtained by contraction
rather than enumeration — so the denominator need never scale with vocabulary.

Under a **canonical** (right-orthogonal) parameterisation the partition function
is not merely cheap, it is identically 1 and costs nothing at all.

The open question is what that costs in quality, and whether context can still
reach into a chain constrained that way.

## What is measured so far

German word forms, held-out bits per word. Byte alphabet, 10-symbol chain.

| model | r | bits | note |
|---|---|---|---|
| byte bigram | — | 30.37 | baseline |
| byte trigram | — | 30.31 | baseline |
| free cores + explicit Z | 8 | 30.43 | contraction costs `V * r^3` per position |
| free cores + explicit Z | 32 | 28.92 | beats trigram |
| canonical, QR retraction | 8 | 41.51 | `Z = 1` brute-forced |
| canonical, convergent NS | 8 | 32.45 | `Z = 1`, residual 3.6e-07 |

Three things this suggests, none of them safe yet:

1. **Canonical form is not free.** After the retraction bug was fixed it still
   trails free cores by roughly 2 bits at `r=8`. That is the price of a
   normaliser that does not scale with vocabulary. Whether the gap closes at
   larger `r` is unmeasured and is the first question in PLAN.
2. **Depth costs more than width.** The same data as an 80-step binary chain
   sits near 38 bits and climbs slowly; as a 10-step byte chain it reaches 30.4.
   Chain length, not alphabet size, dominated every comparison run so far.
3. **Rank scales badly, but unevenly.** Roughly 0.75 bits per doubling of `r`
   against 4x the parameters — while the per-position *effective* rank shows only
   ~4 of 8 dimensions carrying signal, and not uniformly along the chain.

## Quickstart

```bash
uv sync
uv run pytest -q                         # do this first, always
uv run python scripts/run.py baselines --words data/de.txt
uv run python scripts/run.py rank      --words data/de.txt --epochs 12
uv run python scripts/run.py depth     --words data/de.txt --r 8
uv run python scripts/run.py lock-dof  --words data/de.txt --r 8
```

Everything runs on one CPU core in seconds to minutes at these sizes.

## Data

`data/de.txt` — any newline-delimited German word list. The runs reported here
used a 685,789-entry list, of which 287,487 fit in 10 bytes.

**The provenance of that exact file was not recorded during the session that
produced these numbers.** Absolute bits/word will shift with a different list;
the qualitative comparisons should not. Record the source before citing any
absolute figure from this repo.

## Reproducibility

`uv.lock` pins the Python environment. New experiment runs default to random seed
`0`; pass `--seed N` to record a different seed. The driver fixes PyTorch to one
CPU thread, and each result should be accompanied by the command, seed, dataset
source and checksum, hardware, held-out bits/word, and canonicality residual.

The historical entries in `results/measured.json` predate this discipline. Their
dataset provenance and random seeds were not recorded, so they are exploratory
evidence rather than independently reproducible benchmark results. The file keeps
invalidated measurements deliberately and labels them with `valid: false`.

## LESSONS

Kept because they were expensive and are the kind of mistake that recurs.

**1. A retraction is not an approximation.**
Muon's quintic Newton-Schulz is *deliberately* non-convergent — it pushes
singular values into a band near 1 and stops, which is right for orthogonalising
a gradient and silently wrong for parameterising a manifold. Used as a
retraction it left the chain with orthogonality residual ~0.4, so `Z != 1`, and
the loss happily rewarded inflating amplitudes. It produced the best-looking
number of the whole project (30.21 bits) and that number was meaningless. The
classic iteration `X <- 1.5X - 0.5 X X^T X` converges to 1e-7 in ~15 steps.
`src/ippitsu/ortho.py` keeps both, and a test asserts that they differ.

**2. The tell was a number that could not be true.**
The bug surfaced when the binary chain reported 9.7 bits/word — below the entropy
of the word list itself. Plausible numbers hid it for hours; an impossible one
exposed it in a minute. Every result in this repo is now paired with a check that
can fail loudly: brute-forced `Z`, canonicality residual, an n-gram floor.

**3. Constraints have arithmetic preconditions.**
The final core must be a tight frame, so the alphabet must be at least as large
as the final bond dimension. Vacuous at `V=256`, and at `V=2` it forces the chain
to taper to `(..., 8, 4, 2)`. Violating it does not raise — it silently
unnormalises the model. `data.legal_dims` exists for this reason.

**4. Do not measure what you have constrained.**
The conditioning experiments used a 0.02 learning-rate multiplier on exactly the
parameters whose effect was then reported as small. That is not a finding.

**5. Reordering does not change a loss surface.**
Evaluating the chain by parallel scan is a real wall-clock win and *not* a
trainability one: associativity means identical function and identical gradients.
This was claimed here before it was checked.

## Layout

```
src/ippitsu/ortho.py       retractions; polar, cayley, canonicality residual
src/ippitsu/chain.py       FreeChain (explicit Z) and CanonicalChain (Z == 1)
src/ippitsu/data.py        word list -> symbol chains; legal bond-dim tapers
src/ippitsu/baselines.py   n-gram floors
src/ippitsu/optim.py       Aurora reconstruction (see REFERENCES)
src/ippitsu/train.py       shared loop; refuses to train a non-canonical chain
scripts/run.py             experiment driver
tests/                     the checks that make results reportable
results/measured.json      every number, with a validity flag
```

See `PLAN.md` for what is open and `REFERENCES.md` for sources.
