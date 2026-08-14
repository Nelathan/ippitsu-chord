# References

## Directly used

- **Unsupervised Generative Modeling Using Matrix Product States** —
  <https://arxiv.org/abs/1709.01662>
  The MPS-as-generative-model line this repo builds on: quantum-inspired
  parameterisation, DMRG-style learning, efficient direct sampling.

- **LiquidAI/LFM2.5-230M-Base** —
  <https://huggingface.co/LiquidAI/LFM2.5-230M-Base>
  The frozen latent generator for the conditioned-head experiments: hidden size
  1024, vocabulary 65536 = 2^16 (which is why the token chain is sixteen sites),
  a hybrid of gated convolution and GQA blocks, and tied embeddings — so the
  matrix the vocabulary tree is bisected from is also the output head. Never
  trained here. Its bits/token is a contender rather than a ceiling, since it
  never saw this corpus and the chain does. The base variant is used
  deliberately: instruction tuning reshapes the final hidden state, and the
  plain next-token latent is what a head should be reading.

- **Aurora** (tilde-research) — <https://github.com/tilde-research/aurora-release>
  Optimiser for tall matrix parameters. Replaces `polar(G)`, whose left-singular
  row norms are non-uniform, with an approximate projection onto the intersection
  of the row-oblique and Stiefel manifolds. `src/ippitsu/optim.py` contains a
  reconstruction from the description, **not** their code.

- **Beyond Masked and Unmasked: Discrete Diffusion Models via Partial Masking**
  (MDM-Prime, NeurIPS 2025) — Chao, Sun, Liang, Lee, Krishnan,
  <https://arxiv.org/abs/2505.18495>, code at
  <https://github.com/chen-hao-chao/mdm-prime>
  The work this project reacts against. A token becomes a sequence of ell
  sub-tokens under base-b encoding, which lets a diffusion model occupy states
  between masked and unmasked and so removes idle steps. Experiments use ell in
  2, 3, 4, 6, 8; the sequence lengthens by that factor.

  Note what it does *not* do, since this repo asserted the opposite for a while:
  it does not factorise over sub-tokens. It considers the product form and
  rejects it because of "(1) an independence assumption and (2) potential
  generation of invalid samples", and models the joint with invalid mass zeroed.
  The joint is represented by enumeration — "exactly C entries in the logit
  outputs for each position" — so the decomposition buys intermediate diffusion
  states, not a smaller denominator. The denominator, not the joint, is where
  this project differs.

- **MDM-Prime-v2** (binary encoding + index shuffling) —
  arXiv 2603.16077, **withdrawn**; code at
  <https://github.com/chen-hao-chao/mdm-prime-v2>

- **Errata: dependency breaks validity** —
  <https://chen-hao-chao.github.io/dependency-breaks-validity/>
  The authors' own retraction, and required reading here. Once p_theta captures
  dependencies among the variables, the MDM loss "CANNOT represent a valid
  variational bound" on the data log-likelihood, so the reported perplexities do
  not stand: at ell = 6, NLL <= 2.596 becomes <= 3.675, perplexity 13.41 becomes
  39.48. The tell was a loss below the entropy of the data — the same impossible
  number that exposed this repo's central bug. Cite Prime for idle steps and
  sample quality, which the errata leaves intact, and not for likelihood.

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
