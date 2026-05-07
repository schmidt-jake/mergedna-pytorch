"""Unit tests for `mergedna.nn.merge`."""

import pytest
import torch
from mergedna.nn import merge as M

_REDUCE_OPS: list[str] = ["mean", "sum", "amax", "amin"]


# ---------- helpers ----------


def _hand_source(groups: list[list[int]], N: int, *, batch: tuple[int, ...] = (), device=None) -> torch.Tensor:
    """Build a (*B, L, N) bool source matrix from an explicit list of input-index groups."""
    sm = torch.zeros(*batch, len(groups), N, dtype=torch.bool, device=device)
    for li, group in enumerate(groups):
        for n in group:
            sm[..., li, n] = True
    return sm


def _validate_sm(sm: torch.Tensor, *, expected_shape: tuple[int, ...]) -> None:
    """Common invariants every merge algorithm must satisfy."""
    assert sm.dtype == torch.bool
    assert sm.shape == expected_shape, (tuple(sm.shape), expected_shape)
    assert (sm.int().sum(dim=-2) == 1).all(), "every column must have exactly one True"
    assert (sm.int().sum(dim=-1) >= 1).all(), "every row must have ≥1 True"


# Parametrize set covering the three merger classes. Each entry is
#   (display name, factory, call kwargs, expected_L_fn(S)).
_MERGER_PARAMS = [
    pytest.param(("Bipartite", lambda: M.Bipartite(), {}, lambda S: S // 2), id="bipartite"),
    pytest.param(("AllToAll", lambda: M.AllToAll(), {"r": 3}, lambda S: S - 3), id="all_to_all_r3"),
    pytest.param(
        ("LocalAllToAll", lambda: M.LocalAllToAll(window_size=4), {"r": 4}, lambda S: S - 4),
        id="local_a2a_w4_r4",
    ),
    # `LocalBipartite` uses per-window-r semantics: total reduction is `per_window_r * num_windows`
    # where `per_window_r = r // num_windows`. The TestMergers fixtures use S=16 with W=4, so
    # num_windows=4 and r=4 → per_window_r=1, total reduction=4, expected_L=12.
    pytest.param(
        ("LocalBipartite", lambda: M.LocalBipartite(window_size=4), {"r": 4}, lambda S: S - 4),
        id="local_bipartite_w4_r4",
    ),
]


@pytest.fixture(params=_MERGER_PARAMS)
def merger(request):
    name, factory, call_kw, expected_L_fn = request.param
    return name, factory(), call_kw, expected_L_fn


# ---------- merge() ----------


class TestMerge:
    @pytest.mark.parametrize("batch", [(), (3,), (2, 4)])
    def test_shape(self, device, batch):
        N, D = 8, 4
        x = torch.randn(*batch, N, D, device=device)
        sm = _hand_source([[0, 1], [2, 3], [4, 5], [6, 7]], N=N, batch=batch, device=device)
        out = M.merge(x, sm)
        assert out.shape == (*batch, 4, D)

    @pytest.mark.parametrize("reduce", _REDUCE_OPS)
    def test_reduction_correctness(self, device, reduce):
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        out = M.merge(x, sm, reduce=reduce)
        torch.testing.assert_close(out[:, 0], getattr(x[:, 0:3], reduce)(dim=-2))
        torch.testing.assert_close(out[:, 1], getattr(x[:, 3:5], reduce)(dim=-2))
        torch.testing.assert_close(out[:, 2], x[:, 5])

    def test_autograd(self, device, subtests):
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for reduce in _REDUCE_OPS:
            with subtests.test(reduce=reduce):
                x = torch.randn(2, 6, 3, device=device, requires_grad=True)
                M.merge(x, sm, reduce=reduce).sum().backward()
                assert x.grad is not None
                assert torch.isfinite(x.grad).all()

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = M.merge(x, sm)
                assert out.shape == (2, 3, 3)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        compiled = torch.compile(M.merge, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(compiled(x, sm), M.merge(x, sm))


# ---------- merge() — weighted reductions ----------


class TestWeightedMerge:
    """Size-weighted reductions used to combine merged tokens (ToMe https://arxiv.org/pdf/2210.09461 §2)."""

    def test_weighted_mean_with_unit_sizes_equals_mean(self, device):
        # Sizes of all-ones must reduce to the plain unweighted mean.
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        unit_sizes = x.new_ones(2, 6)
        torch.testing.assert_close(
            M.merge(x, sm, sizes=unit_sizes, reduce="weighted_mean"),
            M.merge(x, sm, reduce="mean"),
        )

    def test_weighted_mean_default_sizes_equals_mean(self, device):
        # `sizes=None` must default to ones.
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        torch.testing.assert_close(
            M.merge(x, sm, reduce="weighted_mean"),
            M.merge(x, sm, reduce="mean"),
        )

    def test_weighted_mean_hand_computed(self, device):
        # x and per-token sizes hand-picked so the expected weighted mean is computable.
        x = torch.tensor(
            [[[1.0, 0.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]],
            device=device,
        )  # (1, 6, 2)
        sizes = torch.tensor([[1.0, 3.0, 0.0, 2.0, 2.0, 5.0]], device=device)  # (1, 6)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(1,), device=device)
        out = M.merge(x, sm, sizes=sizes, reduce="weighted_mean")
        # Group 0: weighted mean of x[:3] with sizes [1, 3, 0] = (1*1 + 3*3 + 0*5) / 4 = 10/4 = 2.5
        #          (1*0 + 3*4 + 0*6) / 4 = 3.0
        # Group 1: (2*7 + 2*9) / 4 = 32/4 = 8.0; (2*8 + 2*10) / 4 = 36/4 = 9.0
        # Group 2: 5*[11, 12] / 5 = [11, 12]
        expected = torch.tensor([[[2.5, 3.0], [8.0, 9.0], [11.0, 12.0]]], device=device)
        torch.testing.assert_close(out, expected)

    def test_weighted_sum_hand_computed(self, device):
        x = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]], device=device)  # (1, 6, 1)
        sizes = torch.tensor([[1.0, 2.0, 3.0, 1.0, 1.0, 4.0]], device=device)  # (1, 6)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(1,), device=device)
        out = M.merge(x, sm, sizes=sizes, reduce="weighted_sum")
        # Group 0: 1*1 + 2*2 + 3*3 = 14; Group 1: 1*4 + 1*5 = 9; Group 2: 4*6 = 24.
        expected = torch.tensor([[[14.0], [9.0], [24.0]]], device=device)
        torch.testing.assert_close(out, expected)

    def test_autograd_through_x_and_sizes(self, device):
        x = torch.randn(2, 6, 3, device=device, requires_grad=True)
        sizes = (torch.rand(2, 6, device=device) + 0.1).requires_grad_(True)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        M.merge(x, sm, sizes=sizes, reduce="weighted_mean").sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert sizes.grad is not None and torch.isfinite(sizes.grad).all()

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        x = torch.randn(2, 6, 3, device=device)
        sizes = torch.rand(2, 6, device=device) + 0.1
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = M.merge(x, sm, sizes=sizes, reduce="weighted_mean")
                assert out.shape == (2, 3, 3)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        x = torch.randn(2, 6, 3, device=device)
        sizes = torch.rand(2, 6, device=device) + 0.1
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        compiled = torch.compile(M.merge, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(
            compiled(x, sm, sizes=sizes, reduce="weighted_mean"),
            M.merge(x, sm, sizes=sizes, reduce="weighted_mean"),
        )


# ---------- unmerge() ----------


class TestUnmerge:
    def test_round_trip_identity(self, device):
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        sm = torch.eye(N, dtype=torch.bool, device=device).expand(2, N, N).contiguous()
        torch.testing.assert_close(M.unmerge(x, sm), x)

    def test_copies_within_group(self, device):
        x_merged = torch.randn(2, 3, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        unmerged = M.unmerge(x_merged, sm)
        assert unmerged.shape == (2, 6, 3)
        torch.testing.assert_close(unmerged[:, 0], unmerged[:, 1])
        torch.testing.assert_close(unmerged[:, 0], unmerged[:, 2])
        torch.testing.assert_close(unmerged[:, 5], x_merged[:, 2])

    def test_autograd(self, device):
        x = torch.randn(2, 3, 3, device=device, requires_grad=True)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        M.unmerge(x, sm).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        x = torch.randn(2, 3, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = M.unmerge(x, sm)
                assert out.shape == (2, 6, 3)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        x = torch.randn(2, 3, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        compiled = torch.compile(M.unmerge, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(compiled(x, sm), M.unmerge(x, sm))


# ---------- merge() / unmerge() — None source-matrix short-circuit ----------


class TestNoneSourceMatrix:
    """`source_matrix=None` is the documented no-op path so callers don't allocate eye(N)."""

    def test_merge_none_returns_input(self, device):
        x = torch.randn(2, 6, 3, device=device)
        out = M.merge(x, None)
        assert out is x  # identity short-circuit; no copy needed

    def test_merge_none_with_weighted_reduce_returns_input(self, device):
        x = torch.randn(2, 6, 3, device=device)
        sizes = torch.rand(2, 6, device=device) + 0.1
        torch.testing.assert_close(M.merge(x, None, sizes=sizes, reduce="weighted_mean"), x)

    def test_unmerge_none_returns_input(self, device):
        x = torch.randn(2, 6, 3, device=device)
        out = M.unmerge(x, None)
        assert out is x


# ---------- compose() / project_mask() ----------


class TestCompose:
    def test_two_layer_compose(self, device):
        # S1: (B, L1=2, N=4) — merges columns into 2 buckets [{0,1}, {2,3}].
        # S2: (B, L2=1, L1=2) — merges those 2 buckets into 1.
        # Composed (B, L2=1, N=4) should map every original column to row 0.
        s1 = _hand_source([[0, 1], [2, 3]], N=4, batch=(2,), device=device)  # (2, 2, 4)
        s2 = _hand_source([[0, 1]], N=2, batch=(2,), device=device)  # (2, 1, 2)
        composed = M.compose([s1, s2])
        assert composed.dtype == torch.bool
        assert composed.shape == (2, 1, 4)
        assert composed.all()  # every column maps to the only row 0

    def test_compose_preserves_one_hot_invariant(self, device):
        s1 = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)  # (2, 3, 6)
        s2 = _hand_source([[0], [1, 2]], N=3, batch=(2,), device=device)  # (2, 2, 3)
        composed = M.compose([s1, s2])
        _validate_sm(composed, expected_shape=(2, 2, 6))

    def test_compose_raises_on_none_entry(self, device):
        s = _hand_source([[0, 1], [2, 3]], N=4, batch=(2,), device=device)
        with pytest.raises(ValueError, match="None entries"):
            M.compose([s, None])
        with pytest.raises(ValueError, match="None entries"):
            M.compose([None, s])


class TestProjectMask:
    def test_project_lifts_mask_to_input_space(self, device):
        # S maps 6 base positions to 3 merged groups: [{0,1,2}, {3,4}, {5}].
        s = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)  # (2, 3, 6)
        # Mask group 1 (positions 3, 4) and group 2 (position 5).
        mask_l = torch.tensor([[False, True, True], [True, False, True]], device=device)
        out = M.project_mask(mask_l, s)
        expected = torch.tensor(
            [[False, False, False, True, True, True], [True, True, True, False, False, True]], device=device
        )
        assert out.dtype == torch.bool
        torch.testing.assert_close(out, expected)

    def test_project_mask_none_returns_input(self, device):
        mask = torch.tensor([[True, False, True]], device=device)
        out = M.project_mask(mask, None)
        assert out is mask


# ---------- with_identity_prefix() ----------


class TestWithIdentityPrefix:
    """Block-diagonal embedding used to protect register tokens from a merge step."""

    def test_zero_prefix_is_identity_op(self, device) -> None:
        sm = _hand_source([[0, 1], [2, 3]], N=4, device=device)
        out = M.with_identity_prefix(sm, num_prefix=0)
        assert out is sm

    @pytest.mark.parametrize("batch", [(), (3,), (2, 4)])
    def test_block_structure(self, device, batch) -> None:
        L, N, R = 3, 6, 2
        sm = _hand_source([[0, 1], [2, 3], [4, 5]], N=N, batch=batch, device=device)
        out = M.with_identity_prefix(sm, num_prefix=R)
        # Expected: identity on top-left, sm on bottom-right, zeros elsewhere.
        assert out.shape == (*batch, R + L, R + N)
        assert out.dtype == torch.bool
        eye = torch.eye(R, dtype=torch.bool, device=device).expand(*batch, R, R)
        assert torch.equal(out[..., :R, :R], eye)
        assert torch.equal(out[..., R:, R:], sm)
        assert not out[..., :R, R:].any()
        assert not out[..., R:, :R].any()

    def test_preserves_float_dtype_for_ste_proxies(self, device) -> None:
        """STE proxies are float — the helper must not silently bool-cast and lose gradient."""
        sm_float = torch.rand(2, 4, 8, device=device)
        out = M.with_identity_prefix(sm_float, num_prefix=2)
        assert out.dtype == sm_float.dtype
        torch.testing.assert_close(out[..., 2:, 2:], sm_float)

    def test_compose_chain_stays_block_diagonal(self, device) -> None:
        """`compose` of register-protected layers stays block-diagonal end-to-end.

        I.e. composition through a chain of register-protected merges leaves register positions
        identity-mapped from input to output.
        """
        # Two layers: 6→4 then 4→3.
        s1 = _hand_source([[0, 1], [2], [3], [4, 5]], N=6, device=device)  # (4, 6)
        s2 = _hand_source([[0, 1], [2], [3]], N=4, device=device)  # (3, 4)
        R = 2
        out = M.compose([M.with_identity_prefix(s1, num_prefix=R), M.with_identity_prefix(s2, num_prefix=R)])
        assert out.shape == (R + 3, R + 6)
        eye = torch.eye(R, dtype=torch.bool, device=device)
        assert torch.equal(out[..., :R, :R], eye)
        assert not out[..., :R, R:].any()
        assert not out[..., R:, :R].any()


# ---------- merger classes (Bipartite / AllToAll / LocalAllToAll) ----------


class TestMergers:
    @pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
    def test_shape(self, device, merger, batch):
        _, instance, call_kw, expected_L_fn = merger
        S, D = 16, 8
        x = torch.randn(*batch, S, D, device=device)
        sm = instance(x, **call_kw)
        _validate_sm(sm, expected_shape=(*batch, expected_L_fn(S), S))

    def test_compose_with_merge_and_unmerge(self, device, merger):
        _, instance, call_kw, expected_L_fn = merger
        S, D = 16, 8
        x = torch.randn(2, S, D, device=device)
        sm = instance(x, **call_kw)
        merged = M.merge(x, sm)
        assert merged.shape == (2, expected_L_fn(S), D)
        assert torch.isfinite(merged).all()
        unmerged = M.unmerge(merged, sm)
        assert unmerged.shape == x.shape
        # Tokens that ended up in the same group must come back identical.
        for b in range(2):
            for li in range(sm.size(-2)):
                cols = sm[b, li].nonzero().flatten()
                if cols.numel() > 1:
                    torch.testing.assert_close(unmerged[b, cols].std(dim=0), torch.zeros(D, device=device))

    def test_autograd_through_merge(self, device, merger):
        _, instance, call_kw, _ = merger
        S, D = 16, 8
        x = torch.randn(2, S, D, device=device, requires_grad=True)
        sm = instance(x, **call_kw)
        # Source-matrix construction uses argmax/topk (non-differentiable), but the gradient
        # should still flow through the subsequent merge step w.r.t. `x`.
        M.merge(x, sm).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_amp_autocast(self, device, merger, autocast_dtypes, subtests):
        _, instance, call_kw, expected_L_fn = merger
        S, D = 16, 8
        x = torch.randn(2, S, D, device=device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    sm = instance(x, **call_kw)
                    out = M.merge(x, sm)
                _validate_sm(sm, expected_shape=(2, expected_L_fn(S), S))
                assert out.shape == (2, expected_L_fn(S), D)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device, merger):
        _, instance, call_kw, _ = merger
        S, D = 16, 8
        x = torch.randn(2, S, D, device=device)

        def _run(t: torch.Tensor) -> torch.Tensor:
            sm = instance(t, **call_kw)
            return M.merge(t, sm)

        compiled = torch.compile(_run, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(compiled(x), _run(x))


# ---------- algorithm-specific tests ----------


class TestBipartite:
    def test_a_tokens_pick_their_best_b_match(self, device):
        # Alternating partition: A = even positions, B = odd positions.
        # Build x so that even-index A-token a_i closely matches the odd-index B-token at slot j_i.
        a = torch.randn(2, 3, 4, device=device)  # (B, Sa=3, D)
        b = torch.empty_like(a)
        b[:, 0] = a[:, 2]  # b at slot 0 ≈ a2
        b[:, 1] = a[:, 0]  # b at slot 1 ≈ a0
        b[:, 2] = a[:, 1]  # b at slot 2 ≈ a1
        # Interleave: original positions [a0, b0, a1, b1, a2, b2] = even/odd partition.
        x = torch.empty(2, 6, 4, device=device)
        x[:, 0::2] = a
        x[:, 1::2] = b
        sm = M.Bipartite()(x)  # (B, L=3, S=6)
        # a0 at original col 0 → best match is b1 (slot 1).
        assert sm[:, 1, 0].all()
        # a1 at original col 2 → best match is b2 (slot 2).
        assert sm[:, 2, 2].all()
        # a2 at original col 4 → best match is b0 (slot 0).
        assert sm[:, 0, 4].all()
        # b-tokens occupy their own slot at their odd original column.
        for li in range(3):
            assert sm[:, li, 1 + 2 * li].all()

    def test_b_tokens_occupy_their_own_slot(self, device):
        # Independent of which A-tokens merge where, every B-token at original odd position 2k+1
        # must hold output slot k — that's the alternating-partition contract.
        D, S = 4, 8
        x = torch.randn(2, S, D, device=device)
        sm = M.Bipartite()(x)  # (B, Sb, S)
        for b in range(2):
            for k in range(S // 2):
                assert sm[b, k, 2 * k + 1], f"b-token at pos {2 * k + 1} not at slot {k}"  # b-tokens at their own l


# ---------- Bipartite r= parameter ----------


class TestBipartiteR:
    @pytest.mark.parametrize("r", [0, 1, 2, 3])
    def test_output_length_with_r(self, device, r):
        # With S=8, alternating gives Sa=Sb=4. L = Sb + (Sa - r) = 8 - r.
        D, S = 4, 8
        x = torch.randn(2, S, D, device=device)
        sm = M.Bipartite(r=r)(x)
        _validate_sm(sm, expected_shape=(2, S - r, S))

    def test_r_zero_is_identity_assignment(self, device):
        # No A-token merges; every original column maps to a unique slot.
        D, S = 4, 8
        x = torch.randn(2, S, D, device=device)
        sm = M.Bipartite(r=0)(x)
        # Every column has exactly one True; every row also has exactly one True (no group > 1).
        assert (sm.int().sum(dim=-2) == 1).all()
        assert (sm.int().sum(dim=-1) == 1).all()

    def test_call_kwarg_overrides_constructor(self, device):
        D, S = 4, 8
        x = torch.randn(2, S, D, device=device)
        # Constructor says r=4 (default ToMe halving), call kwarg says r=1.
        sm = M.Bipartite(r=4)(x, r=1)
        _validate_sm(sm, expected_shape=(2, S - 1, S))

    def test_default_r_full_halving(self, device):
        D, S = 4, 8
        x = torch.randn(2, S, D, device=device)
        sm = M.Bipartite()(x)
        # No r → every A-token merges; L = Sb = S/2.
        _validate_sm(sm, expected_shape=(2, S // 2, S))


class TestLocalAllToAll:
    def test_only_within_window_merges(self, device):
        W, S = 4, 16  # 4 windows of size 4
        x = torch.randn(2, S, 4, device=device)
        sm = M.LocalAllToAll(window_size=W)(x, r=8)
        for b in range(2):
            for li in range(sm.size(-2)):
                cols = sm[b, li].nonzero().flatten()
                windows = (cols // W).unique()
                assert windows.numel() == 1, f"group {li} spans windows {windows.tolist()}"


class TestLocalBipartite:
    def test_only_within_window_merges(self, device):
        W, S = 4, 16  # 4 windows of size 4
        x = torch.randn(2, S, 4, device=device)
        sm = M.LocalBipartite(window_size=W)(x, r=4)  # per_window_r = 1
        for b in range(2):
            for li in range(sm.size(-2)):
                cols = sm[b, li].nonzero().flatten()
                windows = (cols // W).unique()
                assert windows.numel() == 1, f"group {li} spans windows {windows.tolist()}"

    def test_alternating_partition_within_window(self, device):
        # BSM partitions each window into A=even, B=odd. Each merged group should pair an
        # A-token (even within-window index) with a B-token (odd within-window index).
        W, S = 4, 16
        x = torch.randn(1, S, 4, device=device)
        sm = M.LocalBipartite(window_size=W)(x, r=4)  # per_window_r = 1; 1 merged group per window
        merged_rows = (sm.sum(dim=-1) > 1).squeeze(0).nonzero().flatten()  # rows that absorbed > 1
        # Each merged group has one A (even within-window) and one B (odd within-window) token.
        for li in merged_rows.tolist():
            cols = sm[0, li].nonzero().flatten()
            within_window = cols % W
            parities = (within_window % 2).unique()
            assert parities.numel() == 2, f"group {li} cols {cols.tolist()} not bipartite (parities {parities.tolist()})"

    def test_per_window_r_distribution(self, device):
        # r is interpreted globally; per-window allotment is r // num_windows. Total reduction
        # is per_window_r * num_windows (≤ r).
        W = 4
        x = torch.randn(1, 16, 4, device=device)  # num_windows = 4
        # r=8 → per_window_r = 2 → total reduction = 8.
        sm = M.LocalBipartite(window_size=W)(x, r=8)
        assert sm.shape == (1, 16 - 8, 16)
        # r=10 → per_window_r = 2 (10 // 4) → total reduction = 8 (the remainder is lost,
        # matching `LocalSoftSTE`'s STE-backward per-window distribution exactly).
        sm = M.LocalBipartite(window_size=W)(x, r=10)
        assert sm.shape == (1, 16 - 8, 16)

    def test_partial_trailing_window_singletons(self, device):
        # S=18, W=4 → 4 full windows + 2 trailing tokens that pass through unchanged.
        W = 4
        x = torch.randn(1, 18, 4, device=device)
        sm = M.LocalBipartite(window_size=W)(x, r=4)  # per_window_r = 1; total reduction = 4
        assert sm.shape == (1, 14, 18)
        # Trailing tokens (positions 16, 17) should each be their own singleton group at the tail.
        # With L_main = 12, tail tokens occupy rows 12 and 13.
        assert sm[0, 12, 16].item()
        assert sm[0, 13, 17].item()
