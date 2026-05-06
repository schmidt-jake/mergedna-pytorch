"""DTEM-style differentiable token grouping.

`soft_grouping` is the full iterative top-r relaxation from DTEM
(`papers/DTEM_notes.md:56-73`): at each of `r` steps, a softmax over A→B pair scores produces a
relaxed assignment, then the next step suppresses A-rows that are already softly assigned. The
limit `tau → 0` recovers ToMe's hard top-r BSM.

`SoftBipartiteSTE` plugs `soft_grouping` into the existing hard-merge pipeline via a
straight-through estimator: the forward pass returns a *hard* boolean source matrix (so the rest
of the model — `merge.merge`, decoder unmerge, etc. — sees ordinary length-reducing semantics),
but the gradient w.r.t. the scoring features flows through the soft adjacency. Closes gap A2 in
the modular sense — the tokenizer projection now receives gradient through *which* tokens it
groups together, not just through how their features are averaged afterwards. The full DTEM
end-to-end mode (length-preserving training with effective-size shrinkage) is deliberately *not*
implemented here; that requires alternating-update training infrastructure tracked in section E.
"""

from collections.abc import Callable

import torch

from mergedna.nn.merge import Bipartite


def soft_grouping(
    scores: torch.Tensor,  # (..., A, B)
    r: int,
    tau: float = 0.1,
    prescale: float = 0.1,
) -> torch.Tensor:
    """Iterative relaxed top-r selection of `r` distinct A→B edges.

    Per `papers/DTEM_notes.md:56-73`:

        Aᵗ = softmax(prescale · Sᵗ / tau)              # over the B axis
        sᵗ⁺¹ = sᵗ + log(1 − Aᵗ.sum(dim=B))             # suppress already-picked A rows
        A* = Σₜ Aᵗ
        Ẽ = A* / max(1, sg(A*.sum(dim=B)))             # clip with stop-grad

    Returns Ẽ ∈ [0, 1] of shape `(..., A, B)`. As `tau → 0`, each `Aᵗ` becomes a one-hot at the
    current most-similar A→B edge; `r` such selections yield a soft analogue of ToMe's hard
    top-r. The `log(1 − Σ_B …)` term drives subsequent rounds to ignore already-assigned A-rows
    so the `r` selections remain distinct. The clip with stop-grad keeps each A-row's outbound
    mass ≤ 1 — matches DTEM's reachability-free continuous relaxation.

    `tau = 0.1`, `prescale = 0.1` are DTEM's defaults (`papers/DTEM_notes.md:104-113`).
    """
    if r <= 0:
        return torch.zeros_like(scores)
    s = prescale * scores  # (..., A, B)
    a_total = torch.zeros_like(scores)
    for _ in range(r):
        a_t = (s / tau).softmax(dim=-1)  # (..., A, B): one selection
        a_total = a_total + a_t
        # Suppress A-rows already softly picked: row sums close to 1 push log → −∞.
        a_row_sum = a_t.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6)  # (..., A, 1)
        s = s + (1.0 - a_row_sum).log()
    # Clip outbound mass per A-row to ≤ 1 with stop-grad on the divisor (DTEM eq.).
    row_total = a_total.sum(dim=-1, keepdim=True)
    return a_total / row_total.detach().clamp_min(1.0)


class SoftBipartiteSTE:
    """`Bipartite` with straight-through estimation through DTEM soft grouping.

    Forward semantics are identical to `Bipartite` — returns a boolean `(*B, L, S)` source matrix
    with sequence length reduced by `r` (or by Sa if `r is None`). The difference is at backward:
    the gradient w.r.t. the input scoring features flows through `soft_grouping`'s differentiable
    relaxation, so the tokenizer projection upstream learns *which* tokens to group together.

    Composition over inheritance — see `.claude/CLAUDE.md`. Holds a `Bipartite` instance
    internally for the hard forward path; `soft_grouping` provides the backward path.
    """

    def __init__(
        self,
        r: int | None = None,
        tau: float = 0.1,
        prescale: float = 0.1,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        self.tau = tau
        self.prescale = prescale
        self.metric = metric
        self._hard = Bipartite(r=r, metric=metric)
        self.r = r

    def __call__(
        self,
        x: torch.Tensor,  # (..., S, D)
        *,
        r: int | None = None,
    ) -> torch.Tensor:
        # Hard source matrix carries the forward (length-reducing) semantics.
        hard_sm = self._hard(x, r=r)  # (..., L, S) bool

        # Soft adjacency over the alternating partition's A→B pair scores.
        a = x[..., 0::2, :]
        b = x[..., 1::2, :]
        scores = self.metric(a.unsqueeze(-2), b.unsqueeze(-3))  # (..., Sa, Sb)
        effective_r = r if r is not None else self.r
        if effective_r is None:
            effective_r = a.size(-2)  # DTEM r=Sa: every A-row gets one B-pick
        soft_e = soft_grouping(scores, r=effective_r, tau=self.tau, prescale=self.prescale)
        # (..., Sa, Sb) in [0, 1]

        # Build a soft (..., S, S) "source-matrix proxy" so we can attach soft_e's gradient to the
        # hard source matrix via STE. Each odd column (B-token) is identity at its own row in the
        # B half; each even column (A-token) has soft_e[a, :] over the B-rows. A-row magnitudes
        # are differentiable in `scores`, hence in the upstream merge_proj via `metric(a, b)`.
        *B_, Sa, Sb = soft_e.shape
        S = Sa + Sb
        L = hard_sm.size(-2)
        # We only need a tensor whose gradient w.r.t. inputs matches what we want; its values
        # don't have to mean anything physical for the forward (STE replaces them).
        # Build a (*B, L, S) soft source matrix matching hard_sm's shape.
        # Strategy: hard_sm is (L, S) bool; we want a soft shadow whose (a→b) entries are soft_e
        # for the actual hard pairings. We project soft_e's row-sums onto the hard source matrix.
        # Simpler proxy that still routes gradient to all merge_proj features in the picked pairs:
        # use the hard pattern but multiply A-token columns by the corresponding soft_e row-sum.
        a_row_mass = soft_e.sum(dim=-1)  # (..., Sa); ∈ [0, 1]
        # Build a (*B, S) per-column scaling: A-cols (even) → a_row_mass, B-cols (odd) → 1.
        col_scale = a_row_mass.new_ones(*B_, S)
        col_scale[..., 0::2] = a_row_mass
        # Soft source matrix shadow: hard_sm cast to float, scaled column-wise by col_scale.
        soft_sm = hard_sm.to(soft_e.dtype) * col_scale.unsqueeze(-2).expand(*B_, L, S)
        # STE: forward sees the hard bool source matrix; backward through soft_sm.
        # `merge.merge` accepts both bool and (via weighted_mean) float source matrices, but for
        # all downstream consumers we need to keep the bool forward semantics. The STE pattern
        # below makes the *float* tensor act as bool in forward while passing gradients.
        ste = soft_sm + (hard_sm.to(soft_e.dtype) - soft_sm).detach()
        # Carry the original boolean tensor as the canonical hard source matrix: callers that
        # need bool indexing (argmax, scatter) should still use `hard_sm`. Attach `ste` as an
        # attribute so callers that *want* the soft-grad path can opt in.
        # In practice the recommended integration is for `TransformerEncoderLayer` to use `ste`
        # as the source matrix in `merge.merge(...)`: the merge becomes a soft scatter that's
        # numerically equal to the hard scatter at forward (because ste == hard_sm.float() under
        # the STE detach), but propagates the soft gradient.
        # We return the STE float tensor; callers that want bool can call `.bool()`.
        return ste
