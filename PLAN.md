# PLAN

Exploration notes. Ordered roughly by how much each would change the picture, not
by how easy it is. Nothing here is committed work.

## The shape of the thing we are trying to build

A head that emits a **chunk** of symbols as one correlated, exactly normalised
joint — not a per-token softmax, not a denoising loop. Prime arpeggiates the
token across sequence positions; this strikes it as a chord within one. Conditioned on a
transformer hidden state, this would give exact chunk log-probabilities (so clean
policy gradients) without a vocabulary-sized denominator.

Two halves, and they are being probed separately:

- **static** — the generic prior over word forms. Cheap so far: bigram-grade at
  164k parameters, trigram-beating at 655k.
- **contextual** — how a hidden state tilts that prior. Barely probed. This is
  where the design either works or doesn't, and it is the least-explored half.

## Open questions

**Q1 — Does the canonical penalty shrink with rank?**
At `r=8`, canonical form trails free cores by ~2 bits while removing the
`V * r^3` contraction entirely. If that gap narrows at `r=32, 64` the trade is
attractive; if it widens, exact canonicality is a dead end for quality and only
interesting for inference cost. *Sweep both families over r on the byte alphabet
at matched epochs.* This is the single most informative cheap experiment left.

**Q2 — Where does the depth/width exchange rate sit?**
80 binary symbols, 40 dibits, 20 nibbles, 10 bytes are the same data at four
depths. Every comparison so far says shallower wins, but never at matched
parameter count. `scripts/run.py depth` runs this; it has not been run to
conclusion.

**Q3 — Can a canonically-constrained chain be conditioned at all?**
Orthogonal (Cayley) rotation of the bond space preserves `Z = 1` exactly — that
part is verified. Whether it is an adequate conditioning channel is *not*:
the one measurement was crippled by a learning-rate crutch (LESSONS 4). Redo with
a proper two-group schedule and a context that is genuinely external to the
sequence, not derived from its own bytes.

Note the correction: a rotation upstream of a lock *can* move mass between arms,
because the two arms have different gain along different bond directions. The
earlier "rotations cannot throttle" framing was wrong.

**Q4 — Does Aurora help here, and is that even a fair place to ask?**
Every core is a tall matrix (`2048 x 8` at `V=256, r=8`), which is Aurora's target
regime. But the retraction discards row norms before the forward pass sees them,
so Aurora may be balancing a quantity the model throws away. The fair test is on
the **conditioning projection** — a tall matrix whose rows survive into the
computation — not on the cores.

**Q5 — Is the missing orthogonal factor worth its parameters? (measured: yes)**
A binary lock is one point on `St(2r, r)`, `1.5 r^2` dof. Dropping the orthogonal
factor that ties the two arms' output frames gives a clean `r^2` cosine-sine
parameterisation — and costs ~10 bits/word at `r=8`. Recorded as answered, but
worth revisiting at larger `r` where the relative loss may differ.

**Q6 — Re-run the taper.**
Shaping bond dimensions to the measured effective-rank profile appeared to match
uniform `r=16` at 54% of the parameters, but that run used the broken retraction.
The idea survives; the number does not. Re-measure the profile under
`convergent_NS`, then re-cut.

## Leads not yet touched

- **Parallel scan.** Not a trainability fix (LESSONS 5), but 80 sequential steps
  per emitted chunk is a latency problem in any real head. Carry
  `(matrix, log_scale)` pairs to keep the rescaling associative.
- **Position-varying alphabet.** Nothing requires a uniform chunking. Entropy-based
  patching would bound conditional entropy per chunk, which is the same quantity
  that bounds required bond dimension.
- **Scale outside the chain.** If context needs to throttle and the locks must
  conserve, one context-dependent scalar per chunk — set outside the chain —
  keeps the locks canonical and puts the valve where it belongs. Untested.
- **Isometric cores and the optimiser stack.** Canonical form keeps a chain
  conditioned by construction; UsuiTrack already maintains orthogonality via
  Newton-Schulz. The two are aimed at the same failure mode from opposite ends.
- **Ordering.** MDM-Prime shuffles bit order randomly. Required bond dimension is
  set by mutual information across each cut, so the ordering that puts correlated
  bits adjacent is strictly cheaper. Learning or greedily optimising the
  permutation is measurable on a frozen model.

## Discipline

Every reported number carries a canonicality residual and sits above an n-gram
floor, or it is not reported. When a result looks better than expected, find the
check that would have caught it being wrong before believing it.
