---
title: "Learning to Merge Tokens via Decoupled Embedding for Efficient Vision Transformers"
short_name: DTEM
description: Adds a small decoupled embedding module per block whose features (not the residual stream) drive token-merging similarity, plus a continuous-relaxation training procedure that makes top-r selection differentiable. Discretises to ToMe at inference.
authors: [Dong Hoon Lee, Seunghoon Hong]
affiliations: [KAIST]
venue: NeurIPS
year: 2024
arxiv_id: "2412.10569"
arxiv_url: https://arxiv.org/abs/2412.10569
official_code_url: https://github.com/movinghoon/dtem
pdf_path: papers/DTEM.pdf
tags: [token-merging, decoupled-embedding, soft-grouping, differentiable-top-k, vision-transformer]
relevance_to_mergedna: high
builds_on: ToMe
provides_to_mergedna:
  - Decoupled "grouping embedding" — the small per-layer projection MergeDNA cites as the source of its Local Encoder similarity features (not residual-stream features)
  - Continuous relaxation of grouping (iterative softmax for differentiable top-r)
  - Soft merging with effective-size tracking that simulates discrete merging during training
  - Discretise-at-inference pattern (training uses soft, inference equals ToMe BSM)
notable_default_hyperparameters:
  decoupled_dim_d_prime: 64    # for ViT-S/B; 128 for ViT-L
  hidden_layers_in_embedding: 0  # pure affine is enough
  tau: 0.1
  similarity_prescale: 0.1
key_implementation_files_for_reference:
  - dtem/soft_grouping.py
  - dtem/soft_merging.py
  - dtem/embedding_module.py
---

# DTEM — Decoupled Token Embedding for Merging (NeurIPS 2024)

## Why this paper matters for MergeDNA

MergeDNA explicitly cites DTEM as the source of its **"grouping embedding"** in the Local Encoder: the per-token similarity used for merging is computed from a small *decoupled* projection rather than from the main residual-stream features. DTEM's continuous-relaxation training procedure is also what makes MergeDNA's tokenizer end-to-end differentiable.

## Two contributions

1. **Decoupled embedding module** `Z = f(X; φ)` — a lightweight, low-dim projection per Transformer block that is used *solely* to drive the merge decision. Decoupled from the residual feature `X`.
2. **Continuous relaxation** of grouping and merging that makes the discrete bipartite matching of ToMe differentiable, so `φ` (and optionally the backbone) can be trained end-to-end through merge selection.

## The problem with vanilla ToMe

ToMe's grouping uses `K` from self-attention. `K` is an intermediate ViT feature serving two competing roles (contextual encoding *and* merge similarity). Grouping is also discrete (argmax + top-r) → no gradient flows through the *selection* of which tokens to merge. To improve merging you must back-prop through the merge operator alone, which forces full end-to-end fine-tuning of the whole ViT.

## Decoupled embedding module

- Per-block projection `z_i = f(x_i; φ_l)`, with `Z ∈ R^{N×d'}` and **`d' ≪ d`** (e.g., 64 for ViT-S/B, 128 for ViT-L).
- Architecture: a **single affine transformation** is enough. Adding hidden layers gives no real gain.
- **<1% extra parameters and FLOPs.**
- Placed between self-attention and FFN (same site as ToMe's merge), so the attention computation and the decoupled projection can be parallelised.
- Similarity used for grouping: `s_ij = cos(z_i, z_j)` — never `cos(x_i, x_j)` and never `cos(k_i, k_j)`.

## Soft grouping (training-time)

Goal: differentiable top-r selection of `r` distinct A→B edges, approximating ToMe's BSM.

Iterative relaxed top-r over `t = 1..r`:

```
A^t = softmax( S^t / τ )                            # global softmax over all A×B
s^{t+1}_ij = s^t_ij + log(1 − Σ_j a^t_ij)            # suppress already-picked A nodes
```

Then aggregate:

```
A* = Σ_t A^t
ẽ_ij = a*_ij / max(1, sg(Σ_j a*_ij))                # clip + stop-grad
```

Properties: as `τ → 0`, `A^t` → one-hot at the current most-similar A→B pair; the `log(1 − Σ_j a^t_ij)` term drives subsequent steps to ignore A-nodes already softly assigned, ensuring `r` *distinct* selections; the clip `max(1, sg(·))` keeps each A-node's outbound mass ≤ 1 → continuous adjacency, no reachability matrix needed. Default `τ = 0.1`. The similarity is also pre-scaled by 0.1.

## Soft merging (training-time)

Asynchronous update on the two partitions, with size tracking `m_i`. For each B-token `j`:

```
x̂_j ← (m_j x_j + Σ_{i∈A} ẽ_ij m_i x_i) / (m_j + Σ_{i∈A} ẽ_ij m_i)
m̂_j ← m_j + Σ_{i∈A} ẽ_ij m_i
```

For each A-token `i`:

```
m̂_i ← m_i (1 − Σ_j ẽ_ij)
```

The A-token's *feature* is left unchanged but its *effective size* shrinks. Under hard binary `E'`, an A-token's size collapses to 0 → it is effectively removed in subsequent layers via proportional attention. Under the soft `Ẽ`, this is simulated continuously.

## Training and inference

- **Training**: use soft grouping + soft merging; gradients flow through `φ` (and optionally backbone) via the relaxed selection.
- **Inference**: discretise → exactly equivalent to ToMe's BSM. So inference cost = ToMe cost.
- Two integration modes:
  - **Modular**: freeze backbone, train only the decoupled embedding `φ`. Fast, parameter-efficient, works with off-the-shelf checkpoints.
  - **End-to-end**: alternate updates between (a) backbone with discretised merging and (b) embedding `φ` with soft merging. Embedding updates much more frequently because they're cheap.

## Generalisation across reduction rates

Empirically, an embedding trained with reduction rate `r_train` generalises to inference rates `r ≤ r_train`. So set `r_train` to the largest reduction you might use; one trained model covers a range of compute targets.

## Implementation defaults (DeiT-S/B + ViT-L)

| Knob | Value |
|---|---|
| `d'` (decoupled dim) | 64 (S/B), 128 (L) |
| Hidden layers | 0 (pure affine) |
| `τ` | 0.1 |
| Similarity pre-scale | 0.1 |
| `r_train` | 16 (S/B), 8 (L) |
| Module placement | between attention and FFN |
| Modular training | freeze ViT, train only `f(·; φ)` |

## What MergeDNA inherits vs. modifies

- **Inherits**: the *concept* of a decoupled, lightweight projection used only to score merge similarity (called a "grouping embedding" in MergeDNA, citing DTEM).
- **Inherits**: continuous relaxation of grouping + soft merging during training, with discretisation at inference.
- **Modifies**: MergeDNA's grouping is **window-local** (BSM inside each window of 16 bases), not global, so the cost stays linear in N. The Latent Encoder uses *global* ToMe-style merging (`r → K` selection across the whole sequence) only inside the AMTM pre-training task — and there it's used to pick which tokens are *important*, not to compress the residual stream.
