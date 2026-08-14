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

## Cited from a discussion thread, arXiv IDs not yet confirmed

Recorded as titles; verify and replace with links before relying on them.

- *Tensor-Train Joint Modeling for Few-Step Discrete Diffusion*
- *Breaking the Factorization Barrier in Diffusion Language Models*
- MDM-Prime (binary sub-token decomposition + index shuffling) — the
  diffusion-adjacent work this project reacts against. Its 16x sequence-length
  cost is what a chain-inside-one-position is meant to avoid.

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
