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
prior, and it is where the design either works or doesn't. It now works in
sign: a real frozen latent reaches the chain through the entry bond and
generalises across contexts never seen (Q7), spelling out a whole token from
one vector with the partition function identically one. It does not yet work
in magnitude — about 45% of the available context bits are extracted,
and the head is thirty-one times smaller than the softmax it is measured
against rather than the hundreds the design is aiming at (Q9).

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

Q3 — answered in sign: yes, context reaches the chain through the entry bond.
Widening the entry to c = 8 and feeding the one-hot language code as the
boundary vector buys 0.458 bits over the unconditioned chain on the balanced
split, with Z = 1 exact (residual 2.2e-05) and no learned interface anywhere
in the reading. The falsifying control settles attribution: the same
architecture with the labels shuffled does not merely fail to help, it costs
1.093 bits, so the gain is the context and not the parameters the wider first
core added. What remains open is magnitude — 0.458 against a measured budget
of 1.86 to 2.62 bits, and far under the log2(8) = 3 bit Holevo cap, so roughly
a quarter of what is there. Neither arm had converged at 15 sweeps and the
chain is weak on this split anyway (19.92 against a 16.82 word table), so the
shortfall cannot yet be split between an inadequate channel and a chain that
has not learned enough prior to tilt. The rungs at c = 2 and c = 4 need a
learned 8 -> c embedding and were skipped deliberately, since the two
interface-free rungs answer the existence question on their own.

The remaining Q3 detail. Orthogonal
(Cayley) rotation of the bond space preserves Z = 1 exactly; that part is
verified. Whether it is an adequate conditioning channel is not: the one
measurement was crippled by a learning-rate crutch (LESSONS 4). Redo with a
proper two-group schedule and a context that is genuinely external to the
sequence, not derived from its own bytes. A rotation upstream of a lock can
move mass between arms, because the two arms have different gain along
different bond directions; the earlier claim that rotations cannot throttle
was wrong.

Test entry-bond injection first, though: widen the entry bond to c dimensions
and let the context vector, normalised, be the boundary vector itself — the
hidden state collapsing into the chain's first bond, cores untouched, Z = 1
preserved for free. It is the chain-native analog of how a hidden state meets
a softmax head, and strictly cheaper than per-step rotations. Note that the
taper as built opens at d_0 = 1, so this requires a left ramp mirroring the
exit taper; until that exists the entry carries nothing at all.

The bandwidth of that channel is bounded, and tightly. A right-canonical
chain read from a c-dimensional entry satisfies sum over all strings x of
psi_x psi_x^T = I_c exactly — brute-forced to 1e-16 — which makes the string
distribution a POVM on R^c and the context a pure state fed into it. Holevo
then caps the accessible information at log2(c) bits, not the 2 log2(r) an
interior cut gets. Passing k bits of context therefore demands c >= 2^k as a
hard architectural floor: about 3 bits for language identity (c = 8 suffices),
but a real hidden state worth ten bits about the coming word wants c ~ 1024,
which is the model dimension back again. Squeezing the hidden state into a
narrow entry is not a lossy convenience, it is an information bottleneck with
a known ceiling.

This bound is also an experiment, since it predicts a curve rather than a
target. Sweep c over 1, 2, 4, 8 against the measured 1.86–2.62 bit language
budget and the gains should climb the staircase log2(c) and then flatten
against the budget; c = 1 is the unconditioned control, and at c = 8 the
one-hot language code is already the boundary vector, so no learned
projection exists to confound the reading. Gains hugging the staircase mean
the channel runs at capacity; gains far beneath it mean it is broken.

A projection from model dimension d down to c is best avoided rather than
designed: at c = d the hidden state is the boundary vector and there is
nothing to learn at the interface. The reduction does not vanish, it moves
into the chain's own entry taper, which is the better place for it — a matrix
discards directions of h before any symbol is emitted, whereas a taper lets
the first symbols read directions a projection would have thrown away. The wider fork it opens:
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

Q6 — refuted in the form it was posed. Shaping bond dimensions to a measured
mutual-information profile appeared to match uniform r=16 at 54% of the
parameters, but that run used the broken retraction, and the idea itself has
now failed on its own terms: MI lower-bounds required rank and does not predict
it. Peak cut MI over the token tree is 1.84 bits, licensing r = 2 where 256 is
needed (LESSONS 8). An MI-shaped taper would catastrophically under-provision.
What survives is the goal, not the method: the taper should follow the Schmidt
spectrum across each cut, which is measurable by sampling, or be discovered by
two-site sweeps with SVD truncation, which is the same idea done properly.

Q7 — answered: yes, the entry bond generalises across a continuous context.
Fed the 1024-dimensional hidden state of a frozen LFM2.5-230M-Base as the
boundary vector, the chain gains 1.522 bits per token over unconditioned and
crosses the token-unigram floor, with every held-out latent coming from a
document the chain never saw and no context vector ever repeating. That is
not the eight-memorised-columns situation of Q3. Two traps had to be cleared
first and both are recorded in measured.json: raw BPE ids have no exploitable
bit structure until relabelled by frequency rank, and a distribution over
sixteen bits needs bond dimension 256 at the middle cut, below which a wider
entry makes things monotonically worse and looks exactly like conditioning
failing.

Note what would have been concluded from the first pass. At r=32 the numbers
read "conditioning hurts, monotonically in c" -- a clean, plausible, entirely
false finding. What caught it was the floor: the unconditioned chain sat below
a token unigram table, so nothing downstream of it was readable. Keep a floor
next to every conditioning number.

Q9 — How far can the chain head actually go against a softmax? Open, and the
gap is large and now known to be structural. Run to convergence on frozen
latents with the raw hidden state and the embedding tree, the chain reaches
9.454 bits/token where the model's own head reaches 4.834. The matched control
— the unconditioned chain under the same tree ordering — sits at 12.50 (best
12.36), so the ordering is worth ~0.45 bits to the prior and the context ~2.9
to 3.0, about 45% of the 6.44 bits the latent carries about the next token, at
2.18M parameters against 67.1M. Only one seed was run.

The cheap levers are exhausted, which is the useful part. The raw latent over
a centred one was worth 0.549 bits and the embedding tree over frequency rank
1.2, but restoring the latent's magnitude as an extra constant coordinate
(encoding ||h|| as beta/sqrt(||h||^2+beta^2), since appending ||h|| itself
cancels in the normalisation) lands inside seed noise, and forty sweeps
against fourteen buys 0.21 with the curve flat from sweep 23. Nothing free
remains. What is left is capacity, the sweep trainer reaching site 0 only
twice per sweep, and the entry bandwidth of Q8/Q12 — and the first of those is
now the least likely, since the converged r=256 arm sits below the r=512 point
measured beside it at the shorter budget.

Q10 — answered: the vocabulary ordering is a binary tree, and choosing it well
buys rank. A token id's bits are a path down a tree over the vocabulary, and
raw BPE ids make that tree arbitrary. Rebuilt by recursive eigh bisection of
the model's own output embedding, the chain reaches 10.708 bits/token at r=64
where frequency-rank ordering needs r=256 for 10.870, and 9.665 against 10.870
at matched r. Required bond dimension is therefore a property of the ordering
as much as of the data — which is also why r=8 sufficed for structured word
bytes and 256 was wanted for arbitrary ids.

What stays open is the part that transfers. The tree is read off a frozen
model's output embedding, so it is an adaptation lever and not an architectural
one: a fresh pretrain has no embedding to bisect, and the 1.2 bits would have
to come from an ordering learned against the loss instead. That is now the
priority rather than a refinement, and it generalises — the tree, the MI
profiles, and the per-site demands are all statistics of a trained model, so
they diagnose the design without being available to it at pretrain time.
Prefer the learned form of each wherever one exists.

Q11 — measured: the per-site profiles, from the frozen model's own predictive
distributions, before any chain exists. Context demand I(h; x_k | x_<k) is flat
at 0.20 to 0.62 bits across all sixteen levels and sums to 6.44, so a sideload
should be uniform width and there is no taper to exploit on that axis; the
guess that the top of the tree needs context and the leaves do not was wrong.
Conditional cut MI is lower than unconditional only at the first three cuts and
higher from cut nine onward, because once context concentrates the distribution
the surviving tokens correlate more strongly — so sideloading should be
expected to relieve the entry funnel and not the middle. And the profile is the
evidence for LESSONS 8.

Q12 — Sideload the context at every site instead of only at the entry.
Deprioritised, and the reason is worth keeping. It was conceived to lift the
log2(c) ceiling — Holevo binds only while the measurement is fixed, and cores
depending on h make the measurement context-dependent — but the ceiling is
log2(1024) = 10 bits against a latent carrying 6.44, so the entry is not the
binding constraint and no ceiling is being hit. What remains of the case is
narrower: the entry has the bandwidth and the chain does not use it, and
per-site access might be an easier optimisation problem than forcing everything
through bond zero. That is a claim about the trainer, and the trainer is
testable far more cheaply (see the scheduling lead). Its other motivation was
cutting the 1.05M entry taper, which is a parameter argument rather than an
information one. Build it only if the cheaper tests point here.

Exactness survives if the context acts orthogonally on the bond, since
A[x] R with R orthogonal leaves sum_x A[x] A[x]^T unchanged, so Z = 1 holds per
sample with no extra contraction.

The cost hides in the parameterisation, not the width. Thirty-two sideload
dimensions per site is ample for 0.4 bits, but a general orthogonal transform
on a 256-dimensional bond has 32640 degrees of freedom, so mapping into it
costs about a million parameters per site and sixteen million overall — worse
than the softmax head being undercut. Restrict the family instead: Givens
rotations on fixed coordinate pairs, thirty-two angles from a 1024 -> 32
projection per site, keeps the whole head near 1.6M with orthogonality exact by
construction. A shared basis of skew generators across sites is the same trick.

The prize is the entry funnel. Site 0 alone is 1.05M of the current 2.18M and
exists only because all context must enter at bond zero; once context arrives
everywhere, the entry can shrink. The middle stays at r=256 either way, since
Q11 says conditioning does not reduce what the bond carries there. If
rotations prove too weak an action, concatenating the sideload into the bond
(288 -> 256, dimensionally legal) is strictly more expressive but costs a
per-sample Z contraction, which is still no vocabulary sum.

Q8 — How binding is the denominator/bandwidth trade? Z = ||v||^2 holds for
every v only because the distribution is linear in v v^T, and that linearity
is what invokes Holevo and caps the entry at log2(c) bits. A softmax escapes
the cap by making its normaliser depend nonlinearly on the hidden state, which
is precisely the vocabulary-sized sum being avoided here. So entry width is an
information budget, exponential in the bits required: c >= 2^k. At eight to
ten bits of context-to-word information that is c between 256 and 4096, the
order of the model dimension. Worth measuring rather than assuming: how much
context-to-word information a real head actually needs, and whether the chain
approaches its log2(c) capacity or stalls well under it as the one measurement
so far did.

## Leads not yet touched

Schedule the sweep by rank, not flat — tried, and the step-count form of it
lost. Every site gets the same Adam steps per visit, so site 0 — half the
parameters of the whole head and the only place context enters — is optimised
at the same rate as a sixteen-parameter taper leaf; weighting by parameter
count (d_in * d_out) was the first instinct but is wrong regardless, since V
is constant across sites and cancels from every ratio, so mass grows purely
quadratically in rank while a site's real difficulty scales more like rank
itself. A d_in + d_out step-count reallocation (mean-matched to the old flat
count) was built and measured on the r=256 token-head run: 25 sweeps, flat
9.512 bits vs reallocated 9.561, and reallocated had already plateaued by
sweep 18 while flat was still descending. Reallocating steps toward wide sites
costs more wall-clock per step there (bigger matmuls), so equal step *count*
is not equal compute, and the taper/entry sites likely needed their share of
early steps to find a usable subspace before the plateau could use it. The
diff is not implemented in `sweep.py` (reverted; sitting in a local git stash
for reference) — one seed, one budget, not worth carrying as dead code on that
evidence.

What is implemented instead, on the same motivation, is `_cosine_lr` and
`_mup_lr_scale` — reallocating step *size* rather than step *count*, which
sidesteps the wall-clock asymmetry. Measured on the same r=256, 25-sweep
config: flat lr=0.01 (no schedule) 9.512, cosine peak lr=0.01 9.626, cosine
peak lr=0.02 9.599, cosine lr=0.02 + muP fan-in scaling 9.712 — every variant
trailed the plain flat baseline. None of this is a converged budget (25
sweeps at r=256 is ~3 minutes; README's own convergence reference took 40),
so read these as noise, not a ranking, with one exception: muP's `1/fan_in`
scaling throttles the entry site specifically, which is a stability
correction that should be expected to look flat-to-costly this early and only
pay off once a constant lr would otherwise start oscillating near
convergence — not yet observed on the flat baseline itself. Kept as `--mup`
(off by default) and `lr=0.02` as the new peak-lr default for `sweep_train`;
neither claimed as a win, both cheap to revisit once a real to-convergence
budget is spent here.

A flat rank profile may be the right answer, not a placeholder. Q11 found
context demand flat across all sixteen levels, the taper is a correctness
constraint at the ends only, and uniform r has never actually been beaten by a
shaped one here — the MI-shaped attempt failed on its own terms. Worth stating
as a position rather than leaving as an untested default, and worth revisiting
only through two-site sweeps that discover rank from the loss.

Spelling bytes rather than token ids. Still open and still attractive — it is
the tokeniser-free form of the whole design, and bits/byte is already the
reporting currency for it. It needs fresh design rather than a flag: chunking
that is not tied to a tokenizer's boundaries, and care with invalid mass, since
spelling the bytes of a token is a different distribution from spelling free
text and only the second is what a real head emits.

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
