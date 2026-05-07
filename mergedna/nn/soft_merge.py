"""DTEM-style differentiable token grouping.

`soft_grouping` is the full iterative top-r relaxation from DTEM
(https://arxiv.org/pdf/2412.10569 §3.2; reference impl
https://github.com/movinghoon/dtem): at each of `r` steps, a softmax over A→B pair scores
produces a relaxed assignment, then the next step suppresses A-rows that are already softly
assigned. The limit `tau → 0` recovers ToMe's hard top-r BSM.

`SoftBipartiteSTE` and `LocalSoftSTE` plug `soft_grouping` into the existing hard-merge pipeline
via a straight-through estimator: the forward pass returns a *hard* boolean source matrix (so the
rest of the model — `merge.merge`, decoder unmerge, etc. — sees ordinary length-reducing
semantics), but the gradient w.r.t. the scoring features flows through the soft adjacency. This
honors the MergeDNA paper's "differentiable tokenizer" claim — the upstream `merge_proj` learns
*which* tokens to group together, not just how their features are averaged afterwards.
"""

from collections.abc import Callable

import torch

from mergedna.nn.merge import Bipartite, LocalBipartite


def soft_grouping(
    scores: torch.Tensor,  # (..., Sa, Sb)
    r: int,
    tau: float = 0.1,
    prescale: float = 0.1,
) -> torch.Tensor:
    """Iterative relaxed top-r selection of `r` distinct A→B edges (DTEM §3.2).

    Per DTEM (https://arxiv.org/pdf/2412.10569 §3.2):

        Aᵗ = softmax(prescale · Sᵗ / tau)              # over the joint (A, B) plane
        sᵗ⁺¹ = sᵗ + log(1 − Aᵗ.sum(dim=B))             # suppress the picked A-row
        A* = Σₜ Aᵗ
        Ẽ = A* / max(1, sg(A*.sum(dim=B)))             # clip with stop-grad

    Each iteration picks one (A, B) edge globally via a softmax over the *full* `(Sa, Sb)`
    plane (not a per-row softmax over B — that would be invariant to the per-row suppression
    update and would collapse `r` iterations into one). After picking, the chosen A-row's
    elements are pushed toward `-inf` via `s += log(1 − a_row_sum)` so the next iteration
    selects a *different* A-row. After `r` iterations, exactly `r` A-rows have row-sum ≈ 1
    (absorbed); the remaining `(Sa - r)` A-rows have row-sum ≈ 0 (kept alive).

    Internal math runs in fp32 regardless of caller dtype: BF16 has insufficient precision
    near 1.0 for `(1 − mass).log()` (the suppression step pushes mass close to 1, and BF16
    rounds `1 − 1e-3` to 1 → log produces -inf → NaN). Result is cast back to the input dtype.

    `(prescale, tau) = (0.1, 0.1)` reparameterizes DTEM's released `(tau1, tau2)` defaults.
    DTEM's released code (https://github.com/movinghoon/dtem; `dtem/dtem.py:113-148`,
    `train.py:57-59`) uses two temperatures: `tau1=0.1` applied once before the loop and
    `tau2=0.1` applied each iteration. The local recurrence is algebraically equivalent
    when `tau = tau2` and `prescale = 1/tau1` (so log-suppression terms enter with the
    same magnitude per iteration). At our defaults the first-iteration softmax sees
    `1·scores`; at DTEM's defaults it would see `100·scores` — a sharpness gap that
    materially changes the relaxation. We default to the smoother end of that range.

    DTEM's released code also applies a hard top-`k2=3` pre-mask per A-row before this
    loop (`dtem.py:120-121`) so the relaxation operates on a `(Sa, 3)` plane; we operate
    on the full `(Sa, Sb)` plane. Neither `tau1`, `tau2`, nor `k2` is in DTEM §4.1 of
    the paper — those are release-code defaults.
    """
    if r <= 0:
        return torch.zeros_like(scores)
    in_dtype = scores.dtype
    *_, sa, sb = scores.shape
    s = prescale * scores.float()
    a_total = torch.zeros_like(s)
    for _ in range(r):
        # Joint softmax over (Sa, Sb) — picks one edge globally per iteration.
        a_flat = (s.flatten(-2) / tau).softmax(dim=-1)  # (..., Sa*Sb)
        a_t = a_flat.unflatten(-1, (sa, sb))
        a_total = a_total + a_t
        # Per-A-row suppression: a_t.sum(-1) is ~1 at the picked row, ~0 elsewhere; the log
        # term broadcasts across B in that row, pushing it toward -inf for the next iteration.
        a_row_sum = a_t.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6)
        s = s + (1.0 - a_row_sum).log()
    # Clip outbound mass per A-row to ≤ 1 with stop-grad on the divisor (DTEM eq.).
    row_total = a_total.sum(dim=-1, keepdim=True)
    return (a_total / row_total.detach().clamp_min(1.0)).to(in_dtype)


def _build_ste_proxy(hard_sm: torch.Tensor, a_row_mass: torch.Tensor) -> torch.Tensor:
    """STE-attach `a_row_mass` gradient to a hard bool source matrix.

    Returns a float tensor that equals `hard_sm.float()` numerically in forward (so downstream
    `merge.merge` / `merge.unmerge` see standard hard semantics), but whose gradient w.r.t. the
    upstream features flows through `a_row_mass`. Mechanism: scale A-token columns (even
    positions in S) of `hard_sm.float()` by `a_row_mass`; B-token columns are scaled by 1.

    `a_row_mass` is the per-A-token cumulative outbound soft mass in [0, 1] — typically
    `soft_grouping(scores, ...).sum(-1)`. Caller is responsible for matching its shape to the
    expected `Sa = ceil(S/2)` number of A-tokens.
    """
    *B_, _L, S = hard_sm.shape
    col_scale = a_row_mass.new_ones(*B_, S)
    # Alternating partition: A-tokens occupy even positions globally (matches Bipartite /
    # LocalSoftSTE's per-window alternating partition since W is always even).
    col_scale[..., 0::2] = a_row_mass
    soft_sm = hard_sm.to(a_row_mass.dtype) * col_scale.unsqueeze(-2).expand_as(hard_sm)
    return soft_sm + (hard_sm.to(a_row_mass.dtype) - soft_sm).detach()


class SoftBipartiteSTE:
    """`Bipartite` with straight-through estimation through DTEM soft grouping.

    Forward semantics are identical to `Bipartite` — returns a `(*B, L, S)` source matrix with
    sequence length reduced by `r` (or by Sa if `r is None`). The difference is at backward: the
    gradient w.r.t. the input scoring features flows through `soft_grouping`'s differentiable
    relaxation, so the tokenizer projection upstream learns *which* tokens to group together.

    Composition over inheritance. Holds a `Bipartite` instance internally for the hard forward
    path; `soft_grouping` provides the backward path.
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
        hard_sm = self._hard(x, r=r)  # (..., L, S) bool

        # Soft adjacency over the alternating partition's A→B pair scores.
        a = x[..., 0::2, :]
        b = x[..., 1::2, :]
        scores = self.metric(a.unsqueeze(-2), b.unsqueeze(-3))  # (..., Sa, Sb)
        effective_r = r if r is not None else self.r
        if effective_r is None:
            effective_r = a.size(-2)  # DTEM r = Sa: every A-row gets one B-pick
        # Cap at Sa so the soft-grouping iteration stays within the partition's row count.
        effective_r = min(effective_r, a.size(-2))
        soft_e = soft_grouping(scores, r=effective_r, tau=self.tau, prescale=self.prescale)
        a_row_mass = soft_e.sum(dim=-1)  # (..., Sa)
        return _build_ste_proxy(hard_sm, a_row_mass)


class LocalSoftSTE:
    """`LocalBipartite` with straight-through estimation through DTEM soft grouping.

    Forward = per-window BSM (alternating A=even/B=odd partition, top-`r//num_windows` A→best-B
    merges per window). Backward routes gradient through `merge_proj` via the same per-window
    alternating partition under DTEM's iterative soft-top-r relaxation — so forward selection
    and backward gradient attribution use the *same* algorithm. This is what makes the STE proxy
    well-defined: the per-A-token soft outbound mass `a_row_mass` corresponds 1:1 to the hard
    forward's per-A-token "did this A get merged" signal.

    Honors the MergeDNA paper's "differentiable tokenizer" claim for the local encoder
    (https://arxiv.org/pdf/2511.14806 §3 + DTEM https://arxiv.org/pdf/2412.10569 §3.2). Trailing
    partial-window tokens (when `S % W != 0`) are treated as fixed: they receive no soft
    gradient, matching the forward path's "stay as singletons" rule.
    """

    def __init__(
        self,
        window_size: int,
        tau: float = 0.1,
        prescale: float = 0.1,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        self.window_size = window_size
        self.tau = tau
        self.prescale = prescale
        self.metric = metric
        self._hard = LocalBipartite(window_size=window_size, metric=metric)

    def __call__(self, x: torch.Tensor, *, r: int) -> torch.Tensor:
        hard_sm = self._hard(x, r=r)  # (..., L, S) bool

        # Soft adjacency: per-window alternating partition. A = within-window even positions,
        # B = within-window odd positions. Globally (since W is even), this is the same as
        # "even positions are A, odd are B" — and matches `LocalBipartite`'s forward partition.
        *B_, S, D = x.shape
        W = self.window_size
        num_windows = S // W
        x_trim = x[..., : num_windows * W, :].reshape(*B_, num_windows, W, D)
        a = x_trim[..., 0::2, :]  # (..., num_windows, W//2, D)
        b = x_trim[..., 1::2, :]
        scores = self.metric(a.unsqueeze(-2), b.unsqueeze(-3))  # (..., num_windows, Wa, Wb)
        # Per-window r matches `LocalBipartite`'s forward: `r // num_windows` A-tokens per
        # window are softly absorbed (a_row_mass ≈ 1), the rest stay alive (a_row_mass ≈ 0).
        # No `max(1, ...)` floor here — when `r < num_windows` the forward also picks 0 merges
        # in some windows, so backward should attribute zero gradient there too.
        wa = a.size(-2)
        per_window_r = max(0, min(wa, r // num_windows)) if num_windows > 0 else 0
        soft_e = soft_grouping(scores, r=per_window_r, tau=self.tau, prescale=self.prescale)
        # a_row_mass: (..., num_windows, Wa) → flatten to (..., num_windows * Wa) = (..., Sa_covered).
        a_row_mass = soft_e.sum(dim=-1).flatten(-2)
        # Pad with 1s for any A-token in a trailing partial window (no within-window pair → no soft
        # gradient, but we still need shape Sa_total = ceil(S/2) to match `_build_ste_proxy`).
        sa_total = (S + 1) // 2
        if a_row_mass.size(-1) < sa_total:
            pad = a_row_mass.new_ones(*B_, sa_total - a_row_mass.size(-1))
            a_row_mass = torch.cat([a_row_mass, pad], dim=-1)
        return _build_ste_proxy(hard_sm, a_row_mass)
