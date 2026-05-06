---
title: "Token Merging: Your ViT But Faster"
short_name: ToMe
description: Training-free / training-compatible token reduction for ViTs via Bipartite Soft Matching, merging r similar tokens per block. Foundational primitive reused inside MergeDNA's Local Encoder.
authors: [Daniel Bolya, Cheng-Yang Fu, Xiaoliang Dai, Peizhao Zhang, Christoph Feichtenhofer, Judy Hoffman]
affiliations: [Georgia Tech, Meta AI]
venue: ICLR
year: 2023
arxiv_id: "2210.09461"
arxiv_url: https://arxiv.org/abs/2210.09461
official_code_url: https://github.com/facebookresearch/ToMe
pdf_path: papers/ToMe.pdf
tags: [token-merging, vision-transformer, efficiency, bipartite-soft-matching, proportional-attention]
relevance_to_mergedna: high
provides_to_mergedna:
  - Bipartite Soft Matching (BSM) algorithm — used inside MergeDNA's Local Encoder, restricted to local windows
  - Proportional attention (logit += log size) for merged tokens
  - Size-vector / source-matrix bookkeeping idea
  - Choice of placing merge between Attention and MLP, using mean-of-heads K as similarity feature
key_implementation_files_for_reference:
  - tome/merge.py        # bipartite_soft_matching, merge_wavg, merge_source
  - tome/patch/timm.py   # how to wrap a timm ViT block to call merge between attn and MLP
  - tome/utils.py        # parse_r helper for constant / decreasing schedules
---

# ToMe — Token Merging: Your ViT But Faster (ICLR 2023)

## Why this paper matters for MergeDNA

MergeDNA's Local Encoder is built on ToMe. Specifically, MergeDNA reuses ToMe's **Bipartite Soft Matching (BSM)** as the merging primitive (restricted to local windows), and reuses **proportional attention** to account for merged-token sizes in self-attention. The training-time relaxation, however, is taken from DTEM, not ToMe — vanilla ToMe trains the merge by treating it as average pooling and just back-propagating through the merge.

## Core idea

Combine `r` redundant tokens *per Transformer block* using a fast, non-iterative bipartite matcher. This works **off-the-shelf** (no training) for 2× throughput at ≤0.3% accuracy drop, and can also be used during training.

## Where the merge sits inside a block

```
x → Attention → ToMe(merge r tokens) → MLP → ...
```

Inserted *between* Attention and MLP in every block (not before Attention). Reasons: information from soon-to-be-merged tokens has propagated through Attention; and Attention's K matrix is available as the similarity feature.

## Token similarity (the "grouping feature")

- Use the **mean of attention Keys across heads** (denoted `K`) — not `X`, `Q`, or `V`. K best summarizes a token's information.
- **Cosine similarity** between K rows.
- Averaging heads (rather than concatenating) is faster with negligible accuracy loss.

## Bipartite Soft Matching (BSM) — the algorithm

Given `N` tokens, reduce by `r` per block:

1. Partition tokens into two sets `A` and `B` of roughly equal size by **alternating** indices (token 0,2,4,... → A; 1,3,5,... → B). Alternating beats random or sequential filling.
2. For each token `i ∈ A`, draw **one** edge to its single most-similar token in B (by cosine sim of K rows).
3. Keep the top-`r` of these `|A|` edges (the most-similar pairs).
4. **Merge**: for each kept edge (i∈A → j∈B), combine `i` into `j` by size-weighted average of features. Token `j` absorbs `i`.
5. Concatenate A (minus merged-out tokens) back with B → output of length `N−r`.

Why bipartite + one-edge-per-A-node: no iterative clustering → parallelizable, runtime ~negligible; connected components are trivial (each A-node has at most one edge); doesn't bound how many A-nodes can merge into one B-node (B-side is the "keeper" / "absorber"), but matching keeps merges *local* in similarity space.

## Tracking merged-token size

Maintain a vector `s ∈ R^N` of how many original patches each token represents. Initialise to 1, update on each merge: `s_j ← s_j + s_i`.

## Proportional attention

Once tokens represent multiple patches, vanilla softmax under-weights merged tokens. Fix:

```
A = softmax( Q K^T / sqrt(d) + log s )
```

This makes a merged token act like `s` copies of its key. **Necessary for supervised models (AugReg/SWAG/DeiT); not needed for MAE-pretrained ViTs** (MAE already drops tokens during pretraining). When *aggregating* features in step 4 of BSM, also weight by `s` (size-weighted mean), to keep the running mean consistent.

## Training with merging

- Treat the merge as a pooling op; gradient flows through the size-weighted mean the same way it does through average pooling.
- **No Gumbel-softmax / no STE / no extra parameters.** The same training recipe used for vanilla ViT works.
- This is the key contrast with DTEM: ToMe's grouping is a hard top-r selection, so gradients flow only through the *merge* operator — not through the choice of which tokens to merge. DTEM relaxes both.

## Reduction schedules

- **Constant**: `r` tokens removed every block. Empirically near-optimal across 15k randomly sampled schedules.
- **Decreasing**: `2r → 0` linearly across blocks (more reduction early, none late). Faster (reduces sooner) but slightly less accurate.
- A model trained with one `r` value can be re-evaluated with a different `r` — no need for separate models per compute target.

## Ablation defaults (ViT-L/16 MAE, off-the-shelf)

| Knob | Choice |
|---|---|
| Feature for similarity | `K` (mean over heads) |
| Distance | cosine |
| Head aggregation | mean |
| Combine method | size-weighted average |
| Partition | alternating (A=evens, B=odds) |
| Proportional attention | on for supervised, off for MAE |

## Implementation notes for porting to MergeDNA

- The matcher is a few lines: argmax of cosine, top-r, scatter-add.
- BSM is what runs at **inference** in MergeDNA (the soft DTEM relaxation only exists during training).
- MergeDNA restricts the bipartite step to **local windows** of size 16 — the partition into A/B happens *inside* each window, and `r_l` pairs are chosen per window. This preserves linear-time complexity and locality.
- Source-matrix bookkeeping (which original positions belong to which merged token) is what enables MergeDNA's "unmerging" / detokenizer step. Vanilla ToMe only needs the size vector `s`; MergeDNA additionally maintains a binary source matrix `S ∈ {0,1}^{L×N}`.
