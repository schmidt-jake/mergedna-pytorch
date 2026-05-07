"""Algorithms for merging tokens.

Merge algorithms produce a boolean source matrix (B, L, N) that maps how (a batch of) N tokens
should be merged to produce L merged tokens. Only merge-eligible tokens should be passed to these
algorithms (no CLS or register tokens).

Includes:
- bipartite soft matching (ToMe)
- per-window bipartite soft matching (MergeDNA local-encoder primitive, paper-faithful)
- all-to-all top-k
- local top-k (windowed top-r over all i>j pairs; not BSM)
"""

from collections.abc import Callable, Sequence

import torch

# Path-compression unroll bound for `_topk_merge_source_matrix_from_pairs`. Iterating a fixed
# number of times (idempotent past the actual fixpoint) keeps `torch.compile` from re-guarding
# on every distinct sequence length S. 30 covers S up to 2**30 = ~1B — well past anything a
# token-merging sequence will hit in practice.
_PATH_COMPRESSION_STEPS = 30


def merge(
    x: torch.Tensor,
    source_matrix: torch.Tensor | None,
    sizes: torch.Tensor | None = None,
    reduce: str = "mean",
) -> torch.Tensor:
    """Merge tokens in `x` according to `source_matrix` with the specified reduction.

    `reduce` may be one of `"mean"`, `"sum"`, `"amax"`, `"amin"` (which dispatch to
    `torch.Tensor.scatter_reduce`) or `"weighted_mean"` / `"weighted_sum"` (size-weighted variants
    that use `sizes` per ToMe (https://arxiv.org/pdf/2210.09461 §2 "Token sizes"). For weighted
    reductions, `sizes` is a (*B, N)
    tensor of per-input-token weights; if `None`, all weights are 1 (so `weighted_mean` reduces to
    plain `mean`).

    A `None` `source_matrix` is treated as the identity assignment (no merging) and `x` is
    returned unchanged — this avoids materialising a `(*B, N, N)` identity tensor when callers
    short-circuit merging.
    """
    if source_matrix is None:
        return x
    *B, N, D = x.shape
    L = source_matrix.size(-2)
    if reduce in ("weighted_mean", "weighted_sum"):
        S = source_matrix.to(x.dtype)  # (*B, L, N)
        if sizes is None:
            sizes = x.new_ones((*B, N))  # (*B, N)
        weighted = sizes.unsqueeze(-1) * x  # (*B, N, D)
        num = S @ weighted  # (*B, L, D)
        if reduce == "weighted_sum":
            return num
        # `torch.finfo(x.dtype).tiny` is dtype-aware: under fp16 autocast the legacy 1e-9
        # constant rounded to 0 (below fp16's 6e-5 smallest normal), making the clamp a no-op.
        den = (S @ sizes.unsqueeze(-1)).clamp_min(torch.finfo(x.dtype).tiny)  # (*B, L, 1)
        return num / den
    # `source_matrix` is bool (*B, L, N); each column has one True at row l, which is the destination.
    index = source_matrix.int().argmax(dim=-2)  # (*B, N)
    out = x.new_zeros((*B, L, D))
    return out.scatter_reduce(
        dim=-2, index=index.unsqueeze(-1).expand(*B, N, D), src=x, reduce=reduce, include_self=False
    )


def unmerge(x: torch.Tensor, source_matrix: torch.Tensor | None) -> torch.Tensor:
    """Unmerge tokens in `x` according to `source_matrix`. Each unmerged token is a copy of its source merged token.

    A `None` `source_matrix` is treated as the identity assignment and `x` is returned unchanged.
    """
    if source_matrix is None:
        return x
    D = x.size(-1)
    index = source_matrix.int().argmax(dim=-2)  # (*B, N)
    return x.gather(dim=-2, index=index.unsqueeze(-1).expand(*index.shape, D))


def compose(sms: "Sequence[torch.Tensor | None]") -> torch.Tensor:
    """Compose layer-wise source matrices into one cumulative `(..., S_out, S_in)` bool matrix.

    Each `S_l` is bool with exactly one True per column (one-hot assignment), so the float matmul
    of stacked `S_l` matrices is exact and the final `.bool()` recovers a valid source matrix.
    Raises `ValueError` if any entry is `None` — `None` means the corresponding encoder layer
    skipped merging and there is no source matrix to compose.
    """
    first = sms[0]
    if first is None:
        raise ValueError("cannot compose source matrices: list contains None entries")
    out = first.float()
    for s in sms[1:]:
        if s is None:
            raise ValueError("cannot compose source matrices: list contains None entries")
        out = s.float() @ out
    return out.bool()


def project_mask(mask: torch.Tensor, source_matrix: torch.Tensor | None) -> torch.Tensor:
    """Project a `(*B, L)` bool mask through `source_matrix` to a `(*B, S)` bool mask.

    Bool-typed thin wrapper over `unmerge`: each input position inherits the mask flag of the
    merged token that owns it. When `source_matrix is None`, the input mask is returned unchanged.
    """
    if source_matrix is None:
        return mask
    index = source_matrix.int().argmax(dim=-2)  # (*B, S)
    return mask.gather(dim=-1, index=index)


def with_identity_prefix(source_matrix: torch.Tensor, *, num_prefix: int) -> torch.Tensor:
    """Embed `source_matrix` in a `(*B, num_prefix + L, num_prefix + N)` block-diagonal matrix.

    The top-left `num_prefix × num_prefix` block is the identity (each prefix position maps to
    itself); the bottom-right block is `source_matrix`; the off-diagonal blocks are zero. This is
    the natural source-matrix extension when a sequence carries a non-mergeable prefix
    (e.g. register tokens) — the prefix tokens pass through every merge step unchanged, and
    `merge.merge` / `merge.unmerge` continue to work without special-casing the prefix.

    Dtype is preserved: bool inputs (hard mergers) yield bool outputs; float inputs (STE proxies)
    yield float outputs with the soft adjacency intact in the bottom-right block. `num_prefix=0`
    is a no-op (returns the input unchanged).
    """
    if num_prefix == 0:
        return source_matrix
    *B, L, N = source_matrix.shape
    out = source_matrix.new_zeros(*B, num_prefix + L, num_prefix + N)
    eye = torch.eye(num_prefix, device=source_matrix.device, dtype=source_matrix.dtype)
    out[..., :num_prefix, :num_prefix] = eye
    out[..., num_prefix:, num_prefix:] = source_matrix
    return out


def _one_hot_source_matrix(assignment: torch.Tensor, L: int) -> torch.Tensor:
    """Convert (*B, N) per-token assignments in [0, L) into a (*B, L, N) boolean source matrix."""
    return torch.nn.functional.one_hot(assignment, num_classes=L).mT.bool()


class Bipartite:
    def __init__(
        self,
        r: int | None = None,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        """Bipartite Soft Matching merger from ToMe.

        See https://arxiv.org/pdf/2210.09461 §3 and the reference implementation at
        https://github.com/facebookresearch/ToMe/tree/main/tome.

        `r` is the number of A→B merges per call. When `None` (default), every A-token merges
        into its best B-match — output length is `Sb` (≈ S/2). When set, only the top-`r`
        A-tokens (by best-B-match similarity) merge; non-merging A-tokens occupy fresh output
        slots and total length is `Sa + Sb − r`. `r` is also accepted as a per-call kwarg via
        `__call__`, which overrides the constructor value.
        """
        self.metric = metric
        self.r = r

    def __call__(
        self,
        x: torch.Tensor,  # (..., S, D)
        *,
        r: int | None = None,
    ) -> torch.Tensor:
        """Adapted from https://github.com/facebookresearch/ToMe/blob/main/tome/merge.py.

        Uses ToMe's empirically-best **alternating** partition (A = even indices, B = odd indices)
        rather than the front/back chunk split (ToMe https://arxiv.org/pdf/2210.09461 §3).
        Adjacent positions end up in different partitions, which keeps highly-correlated neighbors
        mergeable.
        """
        *B, S, _ = x.shape
        a = x[..., 0::2, :]  # original positions 0, 2, 4, ...
        b = x[..., 1::2, :]  # original positions 1, 3, 5, ...
        Sa, Sb = a.size(-2), b.size(-2)
        scores = self.metric(a.unsqueeze(-2), b.unsqueeze(-3))  # (..., Sa, Sb)
        score_per_a, a_to_b = scores.max(dim=-1)  # (..., Sa) each
        effective_r = r if r is not None else self.r
        if effective_r is None or effective_r >= Sa:
            # Default ToMe-on-ViT behavior: every A-token merges into its best B-match.
            L = Sb
            a_slots = a_to_b
        else:
            effective_r = max(0, effective_r)
            # Top-`r` A-tokens by best-B-match score merge; the rest take fresh slots in [Sb, L).
            _, top_a = score_per_a.topk(effective_r, dim=-1)  # (..., r)
            merge_mask = torch.zeros(*B, Sa, dtype=torch.bool, device=x.device)
            merge_mask.scatter_(-1, top_a, True)
            # Non-merging A-tokens get sequential slots starting at Sb.
            non_merge_rank = (~merge_mask).long().cumsum(dim=-1) - 1  # (..., Sa)
            a_slots = torch.where(merge_mask, a_to_b, Sb + non_merge_rank)
            L = Sb + (Sa - effective_r)
        # n_to_l is indexed by ORIGINAL position 0..S-1: even positions take their A-slot,
        # odd positions take their own slot l in [0, Sb).
        n_to_l = a_slots.new_empty(*B, S)
        n_to_l[..., 0::2] = a_slots
        n_to_l[..., 1::2] = torch.arange(Sb, device=x.device).expand(*B, Sb)
        return _one_hot_source_matrix(n_to_l, L=L)


def _topk_merge_source_matrix_from_pairs(
    scores: torch.Tensor,  # (*B, P)
    i: torch.Tensor,  # (P,), merger end of each pair (i > j)
    j: torch.Tensor,  # (P,), absorber end of each pair
    r: int,
    S: int,
) -> torch.Tensor:
    """Build a (*B, L, S) source matrix by picking r mergers from the candidate pair list.

    Each token's best partner is the `j` of its highest-scoring pair where it appears as `i`.
    The top-r tokens by best-partner score become mergers; the strict `i > j` direction (caller's
    responsibility, e.g. via `tril_indices`) makes the merge graph a forest, so transitive groups
    resolve with path compression and L = S - r holds even when picked pairs share endpoints.
    """
    *B, P = scores.shape
    i_exp = i.expand(*B, P)
    j_exp = j.expand(*B, P)
    best_score = scores.new_full((*B, S), float("-inf")).scatter_reduce(
        dim=-1, index=i_exp, src=scores, reduce="amax", include_self=True
    )
    # Best partner per merger: sort pairs by score ascending then scatter j; last-write-wins
    # leaves each bucket holding j of the highest-score pair in its group.
    order = scores.argsort(dim=-1)
    best_partner = scores.new_zeros(*B, S, dtype=torch.long).scatter(
        dim=-1, index=i_exp.gather(-1, order), src=j_exp.gather(-1, order)
    )
    _, top_n = best_score.topk(r, dim=-1)  # (*B, r)
    top_absorber = best_partner.gather(-1, top_n)  # (*B, r)
    idx = torch.arange(S, device=scores.device)
    parent = idx.expand(*B, S).clone()
    parent.scatter_(-1, top_n, top_absorber)
    # Path-compress via doubling. Parents always point strictly lower, so ⌈log2 S⌉ steps
    # suffice; we unroll to a fixed `_PATH_COMPRESSION_STEPS` because the gather is idempotent
    # past the actual fixpoint, which keeps the loop count from being a function of S (and thus
    # avoids `torch.compile` recompiling per shape under variable-rate compression).
    for _ in range(_PATH_COMPRESSION_STEPS):
        parent = parent.gather(-1, parent)
    # Dense relabel: survivors take sequential l in original order, mergers inherit their root's l.
    survives = parent == idx
    n_to_l = (survives.long().cumsum(dim=-1) - 1).gather(-1, parent)
    return _one_hot_source_matrix(n_to_l, L=S - r)


class LocalBipartite:
    """Per-window Bipartite Soft Matching merger (MergeDNA's paper-faithful local primitive).

    Reshapes the sequence into non-overlapping windows of size `window_size`, then runs ToMe BSM
    inside each window with an alternating A=even/B=odd partition. Within a window, each A-token
    picks its best B-token by `metric`; the top-`per_window_r` A→B pairs (where `per_window_r =
    r // num_windows`) merge. Trailing tokens in a partial last window pass through as singletons.

    This matches MergeDNA's spec (https://arxiv.org/pdf/2511.14806 §3, "Bipartite soft matching
    restricted to the window") and is the discretized counterpart to `LocalSoftSTE`'s soft
    grouping (which uses the same per-window alternating partition).

    Output length is `num_windows * (W - per_window_r) + tail`, where `tail = S - num_windows*W`
    is the unmerged trailing remainder.
    """

    def __init__(
        self,
        window_size: int,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        self.window_size = window_size
        self.metric = metric

    def __call__(self, x: torch.Tensor, *, r: int) -> torch.Tensor:
        # x: (..., S, D). r is the global per-call reduction; per-window allotment is
        # `r // num_windows` (same convention as LocalSoftSTE's STE backward).
        *B, S, D = x.shape
        W = self.window_size
        num_windows = S // W
        if num_windows == 0:
            raise ValueError(f"sequence length S={S} must be ≥ window_size={W}")
        head = num_windows * W
        tail = S - head

        x_main = x[..., :head, :].reshape(*B, num_windows, W, D)
        a = x_main[..., 0::2, :]  # (*B, num_windows, Wa, D); within-window even positions
        b = x_main[..., 1::2, :]  # (*B, num_windows, Wb, D); within-window odd positions
        Wa, Wb = a.size(-2), b.size(-2)
        scores = self.metric(a.unsqueeze(-2), b.unsqueeze(-3))  # (*B, num_windows, Wa, Wb)
        score_per_a, a_to_b = scores.max(dim=-1)  # (*B, num_windows, Wa) each

        per_window_r = max(0, min(Wa, r // num_windows))
        if per_window_r >= Wa:
            L_w = Wb  # every A-token merges into best B
            a_slots = a_to_b
        else:
            _, top_a = score_per_a.topk(per_window_r, dim=-1)  # (*B, num_windows, per_window_r)
            merge_mask = torch.zeros(*B, num_windows, Wa, dtype=torch.bool, device=x.device)
            merge_mask.scatter_(-1, top_a, True)
            non_merge_rank = (~merge_mask).long().cumsum(dim=-1) - 1
            a_slots = torch.where(merge_mask, a_to_b, Wb + non_merge_rank)
            L_w = Wb + (Wa - per_window_r)

        n_to_l_w = a_slots.new_empty(*B, num_windows, W)
        n_to_l_w[..., 0::2] = a_slots
        n_to_l_w[..., 1::2] = torch.arange(Wb, device=x.device).expand(*B, num_windows, Wb)
        # Offset per-window indices into a global indexing space so windows occupy disjoint
        # output ranges [k*L_w, (k+1)*L_w).
        window_offsets = torch.arange(num_windows, device=x.device, dtype=n_to_l_w.dtype).unsqueeze(-1) * L_w
        n_to_l_main = (n_to_l_w + window_offsets).reshape(*B, head)

        L_main = num_windows * L_w
        if tail > 0:
            tail_idx = torch.arange(L_main, L_main + tail, device=x.device, dtype=n_to_l_main.dtype).expand(*B, tail)
            n_to_l = torch.cat([n_to_l_main, tail_idx], dim=-1)
            return _one_hot_source_matrix(n_to_l, L=L_main + tail)
        return _one_hot_source_matrix(n_to_l_main, L=L_main)


class AllToAll:
    """Top-r merge over all `i > j` pairs of the input sequence.

    Caller supplies `r` per call; the merger scores every pair, picks the r with highest
    similarity, and produces a `(*B, S - r, S)` boolean source matrix.
    """

    def __init__(
        self,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        self.metric = metric

    def __call__(self, x: torch.Tensor, *, r: int) -> torch.Tensor:
        n = x.size(-2)
        i, j = torch.tril_indices(n, n, offset=-1, device=x.device, dtype=torch.long)  # J = n*(n-1)/2
        scores = self.metric(x.index_select(-2, i), x.index_select(-2, j))  # (..., J)
        r = max(1, min(n - 1, r))
        return _topk_merge_source_matrix_from_pairs(scores, i, j, r=r, S=n)


class LocalAllToAll:
    """Top-r merge restricted to within-window pairs.

    Caller supplies `r` per call. The merger enumerates `(i, j)` pairs with `i > j` only inside
    each non-overlapping window of size `window_size`, scores them, and picks the r with highest
    similarity. Trailing tokens in a partial last window stay as singletons (they have no
    within-window pair candidates), so the algorithm stays valid when stacked layers produce
    intermediate lengths that aren't multiples of `window_size` under variable-rate compression.
    """

    def __init__(
        self,
        window_size: int,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.nn.CosineSimilarity(dim=-1),
    ) -> None:
        self.metric = metric
        self.window_size = window_size

    @staticmethod
    def _windowed_pair_indices(
        num_windows: int, window_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Per-window (i, j) tril pair list, then offset by each window's base index. Avoids the
        # O(S²) full tril allocation of a naive implementation — go straight to the O(S·W)
        # candidate set used by the paper's local-window merge primitive. Recomputed each call;
        # `torch.compile`-safe (no Python-level memoization that Dynamo would have to bypass).
        i_win, j_win = torch.tril_indices(window_size, window_size, offset=-1, device=device, dtype=torch.long)
        offsets = (torch.arange(num_windows, device=device, dtype=torch.long) * window_size).unsqueeze(-1)
        i = (i_win.unsqueeze(0) + offsets).flatten()  # (num_windows * P_w,)
        j = (j_win.unsqueeze(0) + offsets).flatten()
        return i, j

    def __call__(self, x: torch.Tensor, *, r: int) -> torch.Tensor:
        s = x.size(-2)
        num_windows = s // self.window_size
        if num_windows == 0:
            raise ValueError(f"sequence length S={s} must be ≥ window_size={self.window_size}")
        i, j = self._windowed_pair_indices(num_windows, self.window_size, x.device)
        scores = self.metric(x.index_select(-2, i), x.index_select(-2, j))  # (..., num_windows * P_w)
        r = max(1, min(s - 1, r))
        return _topk_merge_source_matrix_from_pairs(scores, i, j, r=r, S=s)
