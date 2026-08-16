# IppitsuChord — 一筆

Tensor-train (matrix product state) chains as exactly normalised autoregressive
heads over a chunk of symbols.

一筆 (*ippitsu*) is one stroke of the brush. 一筆書き — one-stroke drawing — is also
the Japanese name for an Eulerian path: a route that crosses every edge exactly
once without lifting the pen. A chord is what you get when the notes sound
together instead of in sequence, and what a straight line does across an arc.

That is the claim in two words. A whole word emitted in one unbroken motion, its
parts struck simultaneously rather than spelled out across time.

Status: exploration. The border of the puzzle is built and a few core pieces
are placed. Most of the middle is missing. Nothing below is a settled result,
and confident conclusions have already been retracted twice (see LESSONS).

## Where it sits

MDM-Prime's real move was breaking the atom: a token stops being indivisible and
becomes a sequence of sub-tokens under a base-b encoding, so a diffusion model
can hold partial knowledge about it — states interpolated between masked and
unmasked, which is what removes the idle steps. Its experiments use two to eight
sub-tokens per token; v2 goes to binary, where the count is log2 of the
vocabulary. The sequence does lengthen by that factor.

What Prime does not do is factorise over those sub-tokens, and this repo's
earlier framing that it did was simply wrong. The paper considers the product
form and rejects it for exactly the two reasons one would expect, "(1) an
independence assumption and (2) potential generation of invalid samples",
modelling the joint instead with the invalid mass zeroed out. The cost is how
the joint is represented — by enumeration, "exactly C entries in the logit
outputs for each position", C being the vocabulary. So the decomposition buys
intermediate diffusion states, not a cheaper denominator.

The denominator is where this project differs, not the joint. Both emit a
correlated joint over the parts; Prime pays a vocabulary-sized sum to normalise
it, and a tensor-train contracts it instead. That is the whole of the claim, and
it is narrower than the one this file used to make.

Within the chunk, what correlation is worth here is measurable, because a chain
at bond dimension 1 is exactly a fully factorised per-bit model. On the 80-step
binary encoding it converges to 40.78 bits/word against 16.80 at r=32, so the
joint is worth 23.98 bits/word. That number describes this repo's own models on
this repo's corpus. It is not a comparison against Prime, which models a joint
too.

There is a cautionary postscript. Prime's authors have withdrawn the v2 preprint
and published an errata: once the model captures dependencies among the
variables, the MDM training loss "CANNOT represent a valid variational bound" on
the data log-likelihood, so the reported perplexities do not stand — at six
sub-tokens, 13.41 reported against 39.48 corrected. The tell was a loss falling
below the entropy of the data, which is the same impossible number that exposed
this repo's central bug (LESSONS 2). It also sharpens what exact normalisation
is for: with Z = 1 by construction, bits/word here is a likelihood outright, not
a bound whose validity has to be argued.

This project asks whether the parts can stay inside the position. One hidden
state, one contraction, the whole composite emitted correlated and exactly
normalised. Structure held in depth within a moment rather than length across
moments.

The ceiling on how much internal structure can be held is a rank — which is to
say, a number of simultaneous voices.

## The question

A softmax head over vocabulary `V` costs a `d x V` matmul and a sum over `V`
logits. A tensor-train chain represents a joint over a chunk of symbols as a
product of small cores, and its partition function is obtained by contraction
rather than enumeration — so the denominator need never scale with vocabulary.

Under a canonical (right-orthogonal) parameterisation the partition function is
not merely cheap, it is identically 1 and costs nothing at all. Canonical form
turns out to be a gauge, not a constraint (see below), so the remaining
question is whether the chain can be trained to quality, and whether context
can still reach into it.

## What is measured

Mixed Germanic + Romance corpus, frequency-weighted (see Data). Held-out bits
per word, byte alphabet, 10-symbol chain, matched 25-epoch sweep, best epoch.

| model | r | bits | note |
|---|---|---|---|
| byte bigram | — | 19.30 | |
| byte trigram | — | 16.99 | |
| word-unigram table | — | 14.29 | frequency lookup + bigram escape; the floor that matters here |
| free cores + explicit Z | 8 | 17.56 | 164k params |
| free cores + explicit Z | 32 | 15.47 | best chain so far; 2.6M params; 1.2 bits behind the table |
| canonical, gauged from trained free | 32 | = free | identical by construction; residual ~1e-6 |
| 80-step binary, end-to-end Adam | 32 | 18.82 | 164k params, matched to byte r=8 |
| 80-step binary, sweep-trained | 32 | 16.80 | 146k params; still descending |
| 40-step dibit, sweep-trained | 32 | 16.67 | 144k params; best at the matched budget; still descending |
| 20-step nibble, sweep-trained | 32 | 16.27 | 279k params; beats byte r=16 at half its parameters |

Three current readings. The first is measured exactly; the other two are not
safe.

Canonical form is a gauge, not a cost. `gauge.py` converts a trained FreeChain
into exact canonical form — identical held-out bits, Z = 1, residual ~1e-6, no
retraining. Train free, gauge afterwards. Constrained training only matters
where the constraint must hold during optimisation (conditioning, PLAN Q3).
How this was learned the long way: LESSONS 6.

No chain yet beats a lookup table. On a frequency-weighted corpus, 85% of
held-out mass is words already seen in training, and a word-frequency table
with a bigram escape sits at 14.29 bits. The corpus's prefix–suffix mutual
information peaks at ~5 bits per cut, which is inside even r=8's Born bound —
but read that with LESSONS 8 in hand, because MI lower-bounds required rank
and does not predict it, and here it under-predicts by two orders of
magnitude on a related task. The corpus holds 102,891 word types (not the
13.5k this file once claimed, which came from the retired German list), so a
table is not as cheap as it looked; the design's target regime is 150k+
vocabularies, where softmax heads sicken and per-position V = 256 does not.

Depth was an optimiser cost, not a model cost — at matched parameters it
inverts into a win. The full granularity ladder at the matched ~150k budget,
sweep-trained: dibit 16.67, binary 16.80, byte 17.56 — finer granularity is
more parameter-efficient, with a mild peak at dibit (the dibit/binary
ordering is not settled; both were still descending at budget). The
end-to-end-Adam penalty is a clean function of depth: 2.0 bits at 80 steps,
0.95 at 40, roughly zero at 20 and 10 — local sweep updates are what depth
needed. The old-era "depth costs enormously" reading was an optimiser
artifact compounded by HMM cores in the binary entries it rested on.
Remaining for PLAN Q2: convergence runs and MI-shaped tapers.

Context reaches the chain, at about a quarter of what is on offer. Widening
the entry bond to eight dimensions and handing it a one-hot language code as
the boundary vector buys 0.458 bits over the unconditioned chain, with Z = 1
exact and no learned interface anywhere — the context vector is the boundary
vector. Shuffling the labels at identical parameter count costs 1.093 bits
instead, so the gain is the context rather than the wider first core. Against
the 1.86–2.62 bits that language identity is measurably worth on that split,
a quarter delivered is a working channel and not yet a good one. These runs
are on a language-balanced sample and are not comparable to the table above,
where the corpus is 86% English and language is nearly uninformative.

Nothing in that experiment required generalisation. Eight one-hot contexts,
each seen thousands of times in training, means the chain never met a context
it had not already memorised — read uncharitably it is eight models sharing
cores and differing only in which of eight boundary vectors is used. That
question has since been answered properly on real latents, below.

The chain runs as an actual LM head, and the entry bond does generalise. With
LiquidAI/LFM2.5-230M-Base frozen, its 1024-dimensional hidden state entering
as the boundary vector and the chain spelling out the next token as sixteen
bits (the vocabulary is 65536 = 2^16), held-out latents drawn from documents
the chain never saw, and no context vector ever repeating:

| head | bits/token | bits/byte | params |
|---|---|---|---|
| the model's own softmax | 4.83 | 1.14 | 67.1M |
| token unigram table | 11.93 | 2.81 | — |
| chain, unconditioned, frequency order | 12.94 | 3.05 | 0.17M |
| chain, unconditioned, tree order | 12.50 | 2.94 | 0.17M |
| chain on the latent, tree order | 9.45 | 2.22 | 2.18M |

Bits/byte is bits/token divided by the measured 4.2487 utf-8 bytes per
held-out target token (`data/LATENTS.json`); it is the tokeniser-independent
currency, and the one a future byte-chunk head will be compared in.

The matched control settles attribution: the tree ordering helps the prior by
about 0.45 bits on its own (best 12.36 before overfitting sets in at sweep 5),
and the remaining 2.9 to 3.0 bits are the context. That carries the chain well
past the unigram floor — which the unconditioned chain never reaches under
either ordering — on a context that is continuous and never seen twice. It is
not yet competitive: about 45% of the ~6.4 bits the latent carries about the
token are being extracted, and the parameter ratio is 31x rather than the
hundreds the design is aiming at. Only one seed was run.

The conditioned arm is now converged, and that matters more than the 0.21 bits
it moved. Forty sweeps against fourteen takes 9.67 to 9.45 and the curve is
flat from sweep 23, so the 4.6 bits still separating this head from the model's
own softmax are structural and not a training budget waiting to be spent.

Two of those bits came from things that cost no parameters at all. Taking the
raw latent instead of a centred, PCA-rotated one is worth 0.55 bits: a fixed
rotation is absorbable into the first core and so a no-op, but centring is
affine, cannot be absorbed, and removing the dominant common direction of a
latent before projecting it onto the sphere destroys information. And the
vocabulary ordering is worth more than that. The third free lever was a null:
the unit-norm boundary discards ||h||, but restoring it as an extra constant
coordinate changes nothing measurable — the latent's direction carries what
the chain can use, its magnitude does not.

The ordering is a binary tree, and choosing it well buys rank. A token id's
bit pattern is a path down a binary tree over the vocabulary — sixteen bits,
sixteen levels, 65536 leaves — and raw BPE ids make that tree arbitrary.
Rebuilding it by recursive eigh bisection of the model's own output embedding,
so that sibling subtrees hold tokens the model treats alike, gives 10.71
bits/token at r=64 where frequency-rank ordering needs r=256 to reach 10.87.
Required bond dimension is a property of the ordering as much as of the data,
which is also why r=8 sufficed for structured word bytes while arbitrary token
ids wanted 256. Both orderings are bijections, so neither adds nor removes
information; only sibling relationships change.

Note what that lever rests on, because it bounds how far the result travels.
The tree is bisected from a frozen model's own output embedding, so it exists
only when adapting a head to a model that has already been trained. A fresh
pretrain has no such matrix to read, and the 1.2 bits bought here would have to
be bought some other way — by learning the ordering against the loss, which is
the version that transfers and is not yet measured. The same caution applies to
every static statistic used here: measured on a frozen model, they are
diagnostics, and only the learned forms are architecture.

The free denominator and the input bandwidth are the same property, traded
against each other. A right-canonical chain read from a c-dimensional entry is
a POVM on that space — the string sum of psi psi^T is the identity, checked to
1e-16 — and Z = ||v||^2 holds for every v precisely because the distribution
is linear in v v^T. That linearity is what invokes Holevo, which caps the
entry bond at log2(c) bits of context. A softmax head has no such ceiling: it
can be made arbitrarily peaked on any word from a small d, because its
normaliser depends nonlinearly on the hidden state — and that dependence is
exactly the vocabulary-sized sum this design refuses to pay. There is no
arrangement that is both denominator-free and cheap on its input.

So the entry width is set by an information budget rather than chosen, and it
is exponential in the bits required: conveying k bits needs c >= 2^k. If
predicting a word from context carries eight to ten bits, c lands between 256
and 4096 — the same order as the model dimension, which is why the design
wants c >= d and cannot economise below it. The cheap thing about this head is
its denominator, not its input.

Every earlier number — the retired German-list era, the invalidated runs, the
measurements the project's first conclusions were drawn from — lives in
`results/measured.json` with validity flags, not here.

## Quickstart

```bash
uv sync
uv run pytest -q                         # do this first, always
uv run python scripts/build_wordlist.py  # builds data/words.txt + data/PROVENANCE.json
uv run python scripts/run.py baselines --words data/words.txt
uv run python scripts/run.py rank      --words data/words.txt --epochs 12
uv run python scripts/run.py depth     --words data/words.txt --r 8
uv run python scripts/run.py lock-dof  --words data/words.txt --r 8
uv run python scripts/run.py gauge     --words data/words.txt --r 32 --epochs 20
uv run python scripts/run.py context-ceiling   --words data/words.txt
uv run python scripts/run.py context-staircase --words data/words.txt --r 16 \
    --sweeps 15 --entries 1,8 --control
```

`context-ceiling` measures what the context is worth before any channel exists
to be graded against it; `context-staircase` runs the conditioned chain and,
with `--control`, the shuffled-context arm that attributes the gain.

The chain as an actual LM head needs frozen latents first. This downloads
LiquidAI/LFM2.5-230M-Base, harvests hidden states, builds the vocabulary tree
and measures the per-site profiles, then trains the head against them.

```bash
uv run --group lm --group data python scripts/build_latents.py --docs 220
uv run python scripts/run.py token-head --words data/latents.pt \
    --entries 1,1024 --r 256 --sweeps 25 --order tree --raw-latent --lr 0.02
```

Runs take seconds to minutes at these sizes on a laptop CPU.

## Data

Entries in `results/measured.json` from before 2026-08 were measured on a
German word-form list whose provenance was never recorded. That list is gone;
those entries are historical evidence, not baselines to reproduce.

`data/words.txt` (gitignored, built by `scripts/build_wordlist.py`) replaces
it: a Germanic + Romance mix — English, German, Dutch, Swedish, French,
Spanish, Portuguese, Italian — pulled from five prose categories of
[Jellyfish042/UncheatableEval-2026-07](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-07)
(`wikipedia_english`, `bbc_news`, `ao3_english`, `wikipedia_nonenglish`,
`ao3_nonenglish`), a July-2026 anti-contamination eval corpus — freshly
published human text, not model output. The math and code categories of that
dataset (arxiv, biorxiv, github) are excluded entirely. Full source URL,
parquet checksum, per-language row counts, and the tokenizer are recorded in
`data/PROVENANCE.json`, regenerated every time `build_wordlist.py` runs.

Unlike the old list, this one is frequency-weighted: each word occurrence in
the source prose is kept, not deduplicated, so common words appear as often as
they do in running text. That is a different quantity than a deduplicated
word-form dictionary, and no number produced against this corpus is comparable
to anything measured before it.

## Reproducibility

`uv.lock` pins the Python environment. Experiment runs default to random seed
0; pass `--seed N` to record a different seed. The driver gives torch all CPU
cores. Each result should be accompanied by the command, seed, dataset source
and checksum, hardware, held-out bits/word, and canonicality residual.

The historical entries in `results/measured.json` predate this discipline.
Their dataset provenance and random seeds were not recorded, so they are
exploratory evidence rather than independently reproducible benchmark results.
The file keeps invalidated measurements deliberately, labelled `valid: false`.

## LESSONS

Kept because they were expensive and are the kind of mistake that recurs.

Lesson 1 — a retraction is not an approximation. Muon's quintic Newton-Schulz
is deliberately non-convergent: it pushes singular values into a band near 1
and stops, which is right for orthogonalising a gradient and silently wrong
for parameterising a manifold. Used as a retraction it left the chain with
orthogonality residual ~0.4, so Z != 1, and the loss happily rewarded
inflating amplitudes. It produced the best-looking number of the whole project
(30.21 bits) and that number was meaningless. The classic iteration
`X <- 1.5X - 0.5 X X^T X` converges to 1e-7 in ~15 steps.
`src/ippitsu/ortho.py` keeps both, and a test asserts that they differ.

Lesson 2 — the tell was a number that could not be true. The bug surfaced when
the binary chain reported 9.7 bits/word, below the entropy of the word list
itself. Plausible numbers hid it for hours; an impossible one exposed it in a
minute. Every result in this repo is now paired with a check that can fail
loudly: brute-forced Z, canonicality residual, a floor. The same failure has
since appeared in published work: MDM-Prime's authors withdrew their v2
preprint after finding that a loss capturing dependencies among the variables
is no longer a valid bound on log-likelihood, and theirs too fell below the
entropy of the data (see REFERENCES). Sub-entropy is not a curiosity, it is
the alarm.

Lesson 3 — constraints have arithmetic preconditions. The final core must be a
tight frame, so the alphabet must be at least as large as the final bond
dimension. Vacuous at V=256; at V=2 it forces the chain to taper to
(..., 8, 4, 2). Violating it does not raise — it silently unnormalises the
model. `data.legal_dims` exists for this reason.

Lesson 4 — do not measure what you have constrained. The conditioning
experiments used a 0.02 learning-rate multiplier on exactly the parameters
whose effect was then reported as small. That is not a finding.

Lesson 5 — reordering does not change a loss surface. Evaluating the chain by
parallel scan is a real wall-clock win and not a trainability one:
associativity means identical function and identical gradients. This was
claimed here before it was checked.

Lesson 6 — a constraint reachable by gauge was never a cost. Days went into
training canonical chains directly — the retraction wars of Lesson 1 — and the
canonical-vs-free gap (~2 bits at r=8 on the old list, 0.3–0.66 on the mixed
corpus) was read as the price of exact normalisation. Then an exact gauge
sweep (`gauge.py`, ~100 lines, eigh square roots, no gradients) canonicalized
a trained FreeChain: identical held-out bits, residual 1e-6. The gap belonged
to the optimiser, not the parameterisation. Before paying to train under a
constraint, check whether it is a gauge you can impose afterwards for free —
and treat every other claim of the form "X costs Y bits" as suspect of the
same conflation until checked.

Lesson 7 — a shortcut is a special case, and special cases expire. The sweep
trainer's whole efficiency rested on Z = ||A_center||_F^2, which telescopes
because left-canonical cores collapse against the identity entering from the
boundary. Conditioning enters as v v^T instead, so the collapse fails the
moment the entry bond widens — silently, and in whichever direction flatters
the loss, which is Lesson 1 wearing a different coat. It was caught by asking
what the derivation assumed rather than by a number looking wrong, which is
the cheaper of the two ways to find it. The general form contracts the context
Gram through the left-canonical sites and reduces to the old expression at
c = 1, so the shortcut was recovered rather than replaced, and a test now
asserts that the naive form really is wrong at c > 1. Before reusing an
identity in a setting its derivation did not cover, re-derive it there.

Lesson 8 — mutual information lower-bounds required rank and does not predict
it. The Born bound 2 log2(r) >= MI is necessary, never sufficient. Measured on
the frozen model's own predictive distributions, peak cut MI over the token
tree is 1.84 bits, which would license r = 2; the measured rank sweep under
that same tree, at a matched fourteen-sweep budget, runs 11.58 bits at r=32,
10.71 at 64, 10.08 at 128, 9.67 at 256 and 9.50 at 512, so the knee is near 256
and even r=32 — sixteen times what MI licenses — is 1.9 bits short of it. Read
that as a matched-budget curve and not a converged frontier: r=256 run to
convergence reaches 9.45, below the r=512 point beside it. The gap between MI
and rank is two orders of magnitude regardless, because
an arbitrary labelling makes the amplitude matrix across a cut generically full
rank however little information crosses it. This retires the MI-shaped taper of PLAN Q6 in
that form: the quantity that sets a taper is the Schmidt spectrum across each
cut, not the information crossing it. The same confusion is why the first
conditioned run at r=32 read "conditioning hurts, monotonically" — a clean,
plausible, entirely false finding, caught only because the unconditioned chain
sat below a token unigram table and so nothing downstream of it was readable.
Keep a floor next to every conditioning number.

Lesson 9 — reusable numerics do not belong in a script. The tree construction
and the profile mathematics were written inside `build_latents.py`, where no
test could reach them, and a clamped binary entropy shipped a NaN: clamping to
1 - 1e-12 rounds to exactly 1.0 in float32, so a near-certain split evaluates
0 * log2(0). Deep levels of a vocabulary tree are mostly near-certain splits,
so that was the common case, not an edge case. Moved to `vocab.py` with tests
asserting the identities such quantities must satisfy — site entropies summing
to the joint, cut MI vanishing at both ends — either of which would have caught
it instantly. Randomised numerics deserve the same suspicion: the first version
of the tree used `torch.pca_lowrank`, so the ordering, and every number
measured against it, was irreproducible between runs.

## Layout

```
src/ippitsu/ortho.py       retractions; polar, cayley, canonicality residual
src/ippitsu/chain.py       FreeChain (explicit Z) and CanonicalChain (Z == 1)
src/ippitsu/gauge.py       exact FreeChain -> CanonicalChain gauge transform
src/ippitsu/sweep.py       DMRG-style sweep trainer; entry-bond conditioning
src/ippitsu/vocab.py       vocabulary tree (eigh bisection) and per-site profiles
src/ippitsu/data.py        word list -> symbol chains; legal bond-dim tapers
src/ippitsu/baselines.py   n-gram floors and the word-unigram table
src/ippitsu/optim.py       Aurora reconstruction (see REFERENCES)
src/ippitsu/train.py       shared loop; refuses to train a non-canonical chain
scripts/run.py             experiment driver
scripts/build_wordlist.py  corpus construction, writes data/PROVENANCE.json
scripts/build_latents.py   frozen-LM latents, vocabulary tree, per-site profiles
tests/                     the checks that make results reportable
results/measured.json      every number, with a validity flag
```

See `PLAN.md` for what is open and `REFERENCES.md` for sources.
