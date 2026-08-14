# References

## Directly used

- **Unsupervised Generative Modeling Using Matrix Product States** —
  <https://arxiv.org/abs/1709.01662>
  The MPS-as-generative-model line this repo builds on: quantum-inspired
  parameterisation, DMRG-style learning, efficient direct sampling.

- **Aurora** (tilde-research) — <https://github.com/tilde-research/aurora-release>
  Optimiser for tall matrix parameters. Replaces `polar(G)`, whose left-singular
  row norms are non-uniform, with an approximate projection onto the intersection
  of the row-oblique and Stiefel manifolds. `src/ippitsu/optim.py` contains a
  reconstruction from the description, **not** their code.

- **MDM-Prime-v2: Binary Encoding and Index Shuffling Enable Scaling of
  Diffusion Language Models** — Chao, Sun, Quan, Lee, Krishnan,
  <https://arxiv.org/abs/2603.16077>
  The work this project reacts against, and the reason for the chord framing.
  Prime breaks the token into parts so a model can hold partial knowledge of
  it, but the parts have to become sequence positions, because the sequence is
  the only place to put them. v2 settles on binary encoding — the same
  decomposition as this repo's 80-step binary chain — plus index shuffling,
  and reports that the subtokenizer's functional form itself inflates
  cross-entropy against common tokenizers. The sixteen-fold part count is not
  the objection — that is simply the price of binary over a large vocabulary.
  The objection is that the parts land in separate slots which a single
  denoising step factorises over, so their correlation must be bought back by
  iterating. A chain inside one position emits that joint in one contraction
  instead. Read from the abstract only; the full paper has not been read here,
  and no number in this repo is a benchmark comparison against it.

## Cited from a discussion thread, arXiv IDs not yet confirmed

Recorded as titles; verify and replace with links before relying on them.

- *Tensor-Train Joint Modeling for Few-Step Discrete Diffusion*
- *Breaking the Factorization Barrier in Diffusion Language Models*

## Background, not directly used

- Muon / Newton-Schulz orthogonalisation (Keller Jordan). The quintic iteration's
  deliberate non-convergence is central to this repo's main bug; see LESSONS.
- DMRG and canonical forms in tensor networks — the reason gradient descent on a
  long matrix product is not the default method in that literature.

## Sibling repositories

Fill in before publishing:

- Chimera (narrow-deep GDN/NLRNN/GQA/AttnRes hybrid) — `TODO`
- UsuiTrack / FlashTrack (Grassmannian low-rank gradient tracking) — `TODO`

The connection to Chimera is not decorative: a linear-recurrent layer *is* a
matrix product with input-dependent transitions, so the backbone already computes
tensor trains as hidden state. This repo asks whether the same structure works as
an explicitly normalised output distribution.
