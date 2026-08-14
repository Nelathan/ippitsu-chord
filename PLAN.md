# PLAN

Exploration notes. Ordered roughly by how much each would change the picture,
not by how easy it is. Nothing here is committed work.

## The shape of the thing we are trying to build

A head that emits a chunk of symbols as one correlated, exactly normalised
joint — not a per-token softmax, not a denoising loop. Prime arpeggiates the
token across sequence positions; this strikes it as a chord within one.
Conditioned on a transformer hidden state, this would give exact chunk
log-probabilities (so clean policy gradients) without a vocabulary-sized
denominator.

Two halves, probed separately. The static half is the generic prior over word
forms, cheap so far. The contextual half is how a hidden state tilts that
prior; it is barely probed, and it is where the design either works or
doesn't.

## Open questions

Q1 — answered: there is no canonical penalty; the form is a gauge.
`gauge.py` canonicalizes a trained FreeChain exactly, identical held-out bits,
residual ~1e-6. Every measured canonical-vs-free gap was retraction-SGD, not
the representation (LESSONS 6). Train free, gauge afterwards. Constrained
training now matters only where the form must hold during optimisation: Q3,
and possibly the deep-binary end of Q2.

Q2 — Where does the depth/width exchange rate sit? Answered in sign, open in
detail. At matched ~150k parameters, sweep-trained: dibit 16.67 < binary
16.80 < byte 17.56 — depth was an optimiser cost (the E2E-Adam penalty runs
2.0 bits at L=80, 0.95 at L=40, ~0 at L=20/10) and with local updates fine
granularity is a parameter-efficiency win, mildly peaked at dibit. Remaining:
convergence runs to settle the dibit/binary ordering (both still descending
at 15 sweeps), MI-shaped tapers instead of uniform r, and eventually learned
bond dimensions via two-site sweeps (see Leads).

Q3 — Can a canonically-constrained chain be conditioned at all? Orthogonal
(Cayley) rotation of the bond space preserves Z = 1 exactly; that part is
verified. Whether it is an adequate conditioning channel is not: the one
measurement was crippled by a learning-rate crutch (LESSONS 4). Redo with a
proper two-group schedule and a context that is genuinely external to the
sequence, not derived from its own bytes. A rotation upstream of a lock can
move mass between arms, because the two arms have different gain along
different bond directions; the earlier claim that rotations cannot throttle
was wrong.

Test entry-bond injection first, though: project the context to d_0
dimensions, normalise, and use it as the boundary vector — the hidden state
collapsing into the chain's first bond, cores untouched, Z = 1 preserved for
free. It is the chain-native analog of how a hidden state meets a softmax
head, and strictly cheaper than per-step rotations. The wider fork it opens:
static cores with context as selector size bonds to the envelope (the prior's
MI profile), while context-generated cores would need only per-conditional
rank at the price of re-contracting Z per token. Where on that spectrum the
design should sit is a measurement, not an argument. First external context
to try: language identity from the corpus metadata — real, discrete, and not
derived from the word's own bytes.

Q4 — Does Aurora help here, and is that even a fair place to ask? Every core
is a tall matrix (2048 x 8 at V=256, r=8), Aurora's target regime. But the
retraction discards row norms before the forward pass sees them, so Aurora may
be balancing a quantity the model throws away. The fair test is on the
conditioning projection — a tall matrix whose rows survive into the
computation — not on the cores.

Q5 — measured: the orthogonal factor tying the two arms is worth its
parameters. Dropping it for a cosine-sine parameterisation (r^2 instead of
1.5 r^2 dof) costs ~10 bits/word at r=8. Worth revisiting at larger r where
the relative loss may differ.

Q6 — Re-run the taper. Shaping bond dimensions to the measured effective-rank
profile appeared to match uniform r=16 at 54% of the parameters, but that run
used the broken retraction. The idea survives; the number does not. Re-measure
the profile under the fixed retraction, then re-cut — or let two-site sweeps
choose the taper directly, which is the same idea done principled.

## Leads not yet touched

Learned bond dimension. Two-site sweeps optimise the merged tensor of two
adjacent cores and split it back by SVD truncation, so a bond grows exactly
when the data pushes mass into directions it lacks and shrinks when singular
values decay — rank discovered by the loss during training rather than
measured beforehand. The MI profile is the static prior for this; where the
two disagree, that is information. The merged tensor is (V d) x (V d), so
adaptation is nearly free at V=2..16 and expensive at V=256 — another point
for fine granularity. Upgrade path for sweep.py once the uniform-r frontier
is mapped.

Context-dependent rank occupancy. Under conditioning, needed rank per cut is
a property of the corpus given the context, not of the corpus: sharp context
should collapse the state into few bond directions, vague context needs the
envelope. A learned taper sizes the envelope; the conditioning rotation
selects the occupied subspace per token. effective_rank conditioned on
context is the diagnostic, once Q3 is active.

Surprise-weighted capacity allocation. Naive frequency-weighted NLL allocates
the shared per-cut spectral budget to frequent words — exactly the mass a
lookup table already handles perfectly. The chain's marginal value lives in
the tail, so an entropy- or surprise-weighted objective would aim capacity
where the value is. Likely behaves contra to naive training; hard to gauge;
recorded so it isn't lost.

Parallel scan. Not a trainability fix (LESSONS 5), but 80 sequential steps per
emitted chunk is a latency problem in any real head. Carry (matrix, log_scale)
pairs to keep the rescaling associative.

Position-varying alphabet. Nothing requires a uniform chunking. Entropy-based
patching would bound conditional entropy per chunk, which is the same quantity
that bounds required bond dimension.

Scale outside the chain. If context needs to throttle and the locks must
conserve, one context-dependent scalar per chunk — set outside the chain —
keeps the locks canonical and puts the valve where it belongs. Untested.

Isometric cores and the optimiser stack. Canonical form keeps a chain
conditioned by construction; UsuiTrack already maintains orthogonality via
Newton-Schulz. The two are aimed at the same failure mode from opposite ends.

Ordering. MDM-Prime shuffles bit order randomly. Required bond dimension is
set by mutual information across each cut, so the ordering that puts
correlated bits adjacent is strictly cheaper. Learning or greedily optimising
the permutation is measurable on a frozen model.

## Discipline

Every reported number carries a canonicality residual or an explicit Z and
sits against the floor that matters, or it is not reported. When a result
looks better than expected, find the check that would have caught it being
wrong before believing it.
