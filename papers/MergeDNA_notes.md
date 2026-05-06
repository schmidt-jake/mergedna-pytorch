---
title: "MergeDNA: Context-aware Genome Modeling with Dynamic Tokenization through Token Merging"
short_name: MergeDNA
description: Hierarchical autoencoder for DNA with a learned, differentiable, context-aware tokenizer built on local-window ToMe + DTEM-style decoupled grouping embeddings, pre-trained jointly with Merged Token Reconstruction and Adaptive Masked Token Modeling.
authors: [Siyuan Li, Kai Yu, Anna Wang, Zicheng Liu, Chang Yu, Jingbo Zhou, Qirong Yang, Yucheng Guo, Xiaoming Zhang, Stan Z. Li]
affiliations: [Zhejiang University, AI Lab Westlake University, BioMap Research]
venue: AAAI
year: 2026
arxiv_id: "2511.14806"
arxiv_url: https://arxiv.org/abs/2511.14806
official_code_url: null  # not announced in the paper
pdf_path: papers/MergeDNA.pdf
tags: [genome-foundation-model, dna, dynamic-tokenization, token-merging, hierarchical-transformer, masked-language-modeling]
relevance_to_implementation: primary  # this is the architecture to implement
builds_on:
  - ToMe       # Bipartite Soft Matching, proportional attention, between-attn-and-MLP placement
  - DTEM       # Decoupled grouping embedding, continuous-relaxation training, discretise-at-inference
total_params: 380M
embed_dim: 1024
local_window_size: 16
component_block_counts:
  local_encoder: 4
  latent_encoder: 20
  latent_decoder: 4
  local_decoder: 2
component_param_counts:
  local_encoder: 51M
  latent_encoder: 253M
  latent_decoder: 51M
  local_decoder: 25M
training_corpus: Multi-Species Genomes (RefSeq)
max_pretraining_seq_len: 4096
pretraining_iterations: 100000
total_loss: "L_MTR(θ) + λ · L'_MTR(θ \\ {φ}) + L_AMTM(θ)  with λ=0.25"
key_artifacts_to_implement:
  - LocalToMeAttn block (local-window attention + DTEM-style soft merge inside each window, threading source matrix S)
  - Source matrix S ∈ {0,1}^{L×N} as first-class state
  - Unmerge operator U(·, S):  Ẑ_N = Sᵀ Ẑ_L
  - Variable-rate compression sampler (L ~ Gaussian centred at N/2, clipped to [0.4N, 0.6N])
  - Global ToMe-attention variant for AMTM pre-training pass
  - 1/group-size adaptive masking sampler
open_questions_paper_does_not_pin_down:
  - Exact form of the grouping-embedding projection (almost certainly DTEM-style affine, dim ~64–128)
  - Exact local-attention variant (sliding-window vs block-local)
  - Per-layer schedule of r_l in the Local Encoder (paper only states overall N → N/2)
  - Storage layout for S at N=4096 (sparse vs index-list)
---

# MergeDNA — Context-aware Genome Modeling with Dynamic Tokenization through Token Merging

## One-paragraph summary

MergeDNA is a hierarchical autoencoder for DNA sequences with a **learned, differentiable, context-aware tokenizer** built on top of ToMe-style token merging (with DTEM-style decoupled grouping embeddings). Raw bases (A/T/C/G) enter a Local Encoder of stacked **local-window attention + token merging** blocks that compress N bases to L≈N/2 variable-length tokens. A Latent Encoder (full attention, Flash) models long-range context over the L tokens. A symmetric Latent Decoder + Local Decoder un-merges back to N positions for reconstruction. Pre-training jointly optimises a **Merged Token Reconstruction** loss (drives the tokenizer) and an **Adaptive Masked Token Modeling** loss (drives content learning, biased toward information-dense tokens identified by the merge structure).

## Architectural skeleton

```
                    ┌────────────────────────────────────────────────┐
   X ∈ {A,T,C,G}^N  │  Local Encoder  E_φ                            │
   ───────────────► │  4 × [ Local-Window Attn → ToMe-Merge ]        │ ─► Z_L ∈ R^{L×D},  S ∈ {0,1}^{L×N}
                    │  embed dim D=1024, window=16, linear-time      │
                    └────────────────────────────────────────────────┘
                                       │
                                       ▼
                    ┌────────────────────────────────────────────────┐
                    │  Latent Encoder E_ψ                            │
                    │  20 × Transformer blocks (full attention,      │ ─► Z'_L ∈ R^{L×D}
                    │  Flash-Attention)                              │
                    └────────────────────────────────────────────────┘
                                       │
                                       ▼
                    ┌────────────────────────────────────────────────┐
                    │  Latent Decoder E_ω (4 blocks, full attn)      │ ─► Ẑ_L ∈ R^{L×D}
                    └────────────────────────────────────────────────┘
                                       │  Unmerge with S:  Ẑ_N = Sᵀ Ẑ_L
                                       ▼
                    ┌────────────────────────────────────────────────┐
                    │  Local Decoder E_ζ (2 blocks, local attn)      │ ─► X̂ ∈ R^{N×|D|}
                    │  reconstruct base-level details                │
                    └────────────────────────────────────────────────┘
```

| Component       | Layers | Block type           | Params |
|-----------------|--------|----------------------|--------|
| Local Encoder   | 4      | Local-Attn + ToMe    | 51 M   |
| Latent Encoder  | 20     | Full Attention       | 253 M  |
| Latent Decoder  | 4      | Full Attention       | 51 M   |
| Local Decoder   | 2      | Local-Attn           | 25 M   |
| **Total**       |        |                      | **380 M** |

Embedding dim `D = 1024`, local window size `16`. Compression target `L = N/2` (variable per step — see MTR below).

## Local Encoder — the differentiable tokenizer

Each Local Encoder layer = **standard local-window self-attention** followed by a **local token-merging module** ("LocalToMeAttn").

### Inputs & state

- `Z^{(l-1)} ∈ R^{N_{l-1} × D}` — current per-position embeddings.
- `S^{(l-1)} ∈ {0,1}^{N_{l-1} × N}` — source matrix mapping current tokens back to their constituent original base positions. Initialised as identity `S^{(0)} = I_N` at input.

### Per-layer step

```
S^{(l)}, Z_{N_l}^{(l)} = LocalToMeAttn^{(l)}( Z_{N_{l-1}}^{(l-1)}, S^{(l-1)}, r_l )
```

Inside each window of fixed size 16:

1. Compute pairwise similarity using a **DTEM-style "grouping embedding"** — a lightweight per-layer projection `z_i = f(x_i; φ_l)` with `d' ≪ D`. Cosine similarity on these vectors, *not* on the residual features.
2. Bipartite soft matching restricted to the window: pick the top-`r_l` most similar pairs.
3. **Soft merge** (training) / hard merge (inference): for each selected pair `(i, j)`, designate one as **keeper** and the other as **merger**. The keeper absorbs the merger by size-weighted average of features. Mark the merger's source-matrix row into the keeper's row in `S^{(l)}`.
4. Tokens *not* selected pass through unchanged (with their `S` row preserved).

The continuous relaxation of grouping & merging follows DTEM directly, so gradients flow through both *which* tokens get merged and *how* they're merged. At inference everything discretises to vanilla ToMe BSM.

### Why local-window?

Linear-time complexity even though raw input N is huge (genomes are long); locality is biologically appropriate — motifs are local, and the "word boundary" decision shouldn't depend on bases megabases away; the Latent Encoder is responsible for global context, *after* tokenization.

### Why differentiable?

The whole point: token boundaries become learnable jointly with the rest of the model — the tokenizer is supervised by the reconstruction and AMTM losses, not chosen ahead of time (k-mer / BPE / VQ are all fixed or pre-trained).

## Latent Encoder — long-range context

Vanilla Transformer encoder, `L` tokens, full self-attention with Flash-Attention. 20 blocks. `Z'_L = E_ψ(Z_L)`. Implementation note: this is the component you'd keep for representation-learning downstream tasks.

## Latent Decoder — token-space reconstruction

`Ẑ_L = E_ω(Z'_L)`. 4 blocks, full attention, symmetric mirror of E_ψ. Used during pre-training to map the latent representation back into the tokenizer's output space (so an MTR loss is computable). For many downstream tasks (especially classification at the sequence level), this can be **discarded** along with the Local Decoder.

## Local Decoder — base-level "detokenizer"

Reconstruction has two stages:

1. **Unmerge** with the source matrix:

   ```
   Ẑ_N = Sᵀ Ẑ_L         # Ẑ_N ∈ R^{N×D}
   ```

   Each original position `j` receives the embedding of the merged token `i` that owned it (i.e., the row `i` for which `S_ij = 1`).
2. **Local-attn refinement**: `X̂ = E_ζ(Ẑ_N)` — 2 local-window attention blocks (mirroring the Local Encoder) refine the base-level details and project to the 4-base output distribution.

## Pre-training objectives

### 1. Merged Token Reconstruction (MTR) — supervises the tokenizer

End-to-end autoencoding loss:

```
L_MTR(θ) = − (1/N) Σ_{i=1..N} log P( X̂_i | X_i; θ )
```

Trains every parameter (`φ, ψ, ω, ζ`) jointly. Drives the Local Encoder to preserve enough information in the merged tokens for the Local Decoder to reconstruct the base sequence.

**Variable compression-rate sampling.** Don't fix `L = N/2`. Instead sample `L` from a Gaussian centred at `N/2` with variance such that `L ∈ [0.4N, 0.6N]`. This exposes `E_φ` to many segmentation budgets → better generalisation, and prevents over-fitting to one compression ratio.

### 2. Adaptive Masked Token Modeling (AMTM) — supervises content

This loss is computed in a **second forward pass** with a *different* mode of merging in the Latent Encoder.

**Step 1 — global token merging inside `E_ψ`.** Replace the standard attention in `E_ψ` with a ToMe-style attention that **merges across the entire sequence** (global, not local windows), reducing `L` tokens to `K < L`:

```
(Z'_K, S') = E_ψ(Z_L, S)         with K < L,  S' ∈ {0,1}^{K×L}
```

`S'` identifies the `K` most-essential tokens — the merger preferentially fuses tokens it sees as redundant/less salient.

**Step 2 — feed the K tokens back through the decoders.** Upsample to `L` via the unmerge `Ẑ_L = U(Z'_K, S')`, then run through Local Decoder to get `X̂`. The reconstruction loss in this pass is denoted `L'_MTR(θ \ {φ})` — it trains the *latent* models to recover context from the K essential tokens, but **Local Encoder φ is held fixed** in this pass (do not update tokenizer here).

**Step 3 — adaptive masking biased to high-information tokens.** For each local token `j`, compute its merge-group size:

```
g_i = Σ_j S'_{i,j}        # how many local tokens merged into latent i
```

Assign to local token `j` (which belongs to group `i`) probability:

```
P_L(j) ∝ w_i = 1 / g_i        (normalised so Σ P_L = 1)
```

Tokens in *large* merge groups (= aggressively merged = redundant) get *low* mask probability; tokens in *singleton/small* groups (= unique, salient) get *high* probability. Sample exactly `K` tokens to mask without replacement (`M_L ∈ {0,1}^L`), then map back to base positions via the source matrix:

```
M_N = U(M_L, S) ∈ {0,1}^N
```

Run the **non-merging** network on the masked input to get `X̃`, and apply masked-LM loss only on the masked positions:

```
L_AMTM(θ) = − (1/K) Σ_{i: M_N(i)=1} log P( X̂_i | X * M_N; θ )
```

### 3. Total loss

```
L_total = L_MTR(θ) + λ · L'_MTR(θ \ {φ}) + L_AMTM(θ)
```

with **λ = 0.25**. The down-weighting of the latent-MTR term is important — ablation shows it's necessary for generalisation. AMTM contributes a further +0.54 over MTR-only (per their ablation table).

In total, three forward passes per training step: (1) standard pass with local-window merging only → `L_MTR`; (2) pass with `E_ψ` doing global ToMe merging → `L'_MTR` and produces `S'` for masking; (3) masked pass with no merging in `E_ψ` → `L_AMTM`.

## Pre-training settings

| Setting | Value |
|---|---|
| Corpus | Multi-Species Genomes (RefSeq) |
| Max sequence length | 4096 bases |
| Iterations | 100,000 |
| Optimizer | AdamW, β=(0.9, 0.95) |
| Base LR | 1e-4 (cosine annealing) |
| Warmup | 10,000 iters |
| Weight decay | 1e-8 |
| Batch size | 256 (per-GPU 8 × grad-accum 16 on 8×A100-80G) |
| Gradient clip | 1.0 |
| λ (latent MTR weight) | 0.25 |

## Inference / downstream usage

The same model can be reconfigured per task:

- **Sequence-level classification/regression**: discard both decoders, fine-tune a head on top of `E_ψ`'s output (`Z'_L`).
- **Token-level (base-resolution) prediction**: keep the Local Decoder; fine-tune a token-level head on `X̂`-space.
- **Generative**: keep the full autoencoder, or just `E_ω + E_ζ`.
- **Long-range tasks**: at inference, `E_ψ` processes `L` tokens uniformly with no merging (the global merging is a *training-only* device for AMTM).

## Architectural choices worth highlighting (for re-implementation)

1. **Local-window attention in encoder & decoder.** Linear time over genome-scale inputs. Matched windows (size 16) make Local Encoder and Local Decoder mirror one another, which the unmerge operator exploits.
2. **Source matrix `S` is first-class state.** It's threaded through every Local Encoder layer and is what makes the unmerge step exact — each merged token knows exactly which base positions it represents. `Ẑ_N = Sᵀ Ẑ_L` is the "detokenizer" primitive.
3. **DTEM-style decoupled grouping embedding.** The merge similarity is *not* computed from the residual features. A small per-layer projection (called "grouping embedding" in MergeDNA, citing Lee & Hong 2024) supplies the features used in cosine similarity. This is what enables modular, gradient-flow-through-selection training.
4. **Two complementary roles of merging.** Local merging in `E_φ` *is* the tokenizer (changes sequence length, drives downstream cost). Global merging in `E_ψ` exists only during AMTM training, to *identify which tokens are important*; it is not part of the model at inference.
5. **AMTM mask probability ∝ 1/group-size.** This is the central content inductive bias: don't waste prediction budget on repetitive low-info regions. The merge structure itself supplies the importance score — no auxiliary importance head.
6. **Variable-rate compression sampling.** During MTR training, sample the reduction so `L ∈ [0.4N, 0.6N]`. Fixed-rate training over-fits.
7. **λ = 0.25 down-weight on latent MTR.** Ablation-confirmed; without this the model regresses. The latent-MTR pass updates `ψ, ω, ζ` only — `φ` is frozen there to avoid the tokenizer collapsing under conflicting signals.
8. **Block depth ratio.** 4-20-4-2 is asymmetric: encoder side has 4 local merging blocks (rich subword formation) and decoder side has only 2 local blocks ("just enough to detokenize"). Ablation: shrinking Local Encoder to 2 blocks (with more Local Decoder) *hurts* performance — depth in the tokenizer matters.
9. **Flash-Attention** is used in `E_ψ` and `E_ω` (the full-attention parts). The local-attention blocks have their own custom kernel.
10. **Three forward passes per step.** Implementation-wise this is the costliest pattern: be sure to reuse `Z_L, S` from the first pass when starting passes 2 and 3, and detach `φ` (Local Encoder) for pass 2 to enforce "θ \ {φ}".

## Evaluation modes (for context, not detail)

- **SFT** (supervised fine-tune) on Genomic Benchmark, Nucleotide Transformer, GUE, SpliceAI, LRB.
- **Zero-shot linear-regression evaluation** on protein-fitness DMS datasets using frozen `E_ψ` embeddings.
- For SFT, encoder blocks are frozen and **LoRA** is used on top, with an MLP head; for token-level tasks the Local Decoder is retained and a base-level head added.

## Open implementation questions / gaps in the paper

- Exact form of the "grouping embedding" projection (MLP vs affine, dim `d'`). DTEM uses pure affine with `d' ∈ {64, 128}` — likely the same is intended.
- Exact local-attention variant (Longformer-style sliding window vs. block-local). The hyper-param table just says "Local-Attn".
- Whether the source matrix `S` is stored as a sparse boolean tensor or as per-token index lists — implementation choice with big memory implications at N=4096.
- The schedule of `r_l` per Local Encoder layer (constant vs. decreasing). Paper reports overall N → N/2; not clear if uniform per-layer.
