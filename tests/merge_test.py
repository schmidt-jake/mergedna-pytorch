"""Unit tests for `mergedna.nn.merge`."""

import pytest
import torch
from mergedna.nn import merge as M

_DEVICES: list[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_REDUCE_OPS: list[str] = ["mean", "sum", "amax", "amin"]


# ---------- fixtures / helpers ----------


@pytest.fixture(params=_DEVICES)
def device(request) -> torch.device:
    return torch.device(request.param)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(42)


def _autocast_dtypes(device: torch.device) -> list[torch.dtype]:
    """The mixed-precision dtypes worth exercising under autocast on the given device."""
    dtypes = [torch.bfloat16]
    if device.type == "cuda":
        dtypes.append(torch.float16)
    return dtypes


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

    def test_amp_autocast(self, device, subtests):
        x = torch.randn(2, 6, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for dtype in _autocast_dtypes(device):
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

    def test_amp_autocast(self, device, subtests):
        x = torch.randn(2, 3, 3, device=device)
        sm = _hand_source([[0, 1, 2], [3, 4], [5]], N=6, batch=(2,), device=device)
        for dtype in _autocast_dtypes(device):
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

    def test_amp_autocast(self, device, merger, subtests):
        _, instance, call_kw, expected_L_fn = merger
        S, D = 16, 8
        x = torch.randn(2, S, D, device=device)
        for dtype in _autocast_dtypes(device):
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
        # x = [a0, a1, a2 | b0, b1, b2] where each b is a permuted copy of an a.
        a = torch.randn(2, 3, 4, device=device)
        b = torch.empty_like(a)
        b[:, 0] = a[:, 2]  # b0 ≈ a2
        b[:, 1] = a[:, 0]  # b1 ≈ a0
        b[:, 2] = a[:, 1]  # b2 ≈ a1
        x = torch.cat([a, b], dim=-2)
        sm = M.Bipartite()(x)
        # Output layout: l = 0..Sb-1 holds b's slots; merged a-tokens land in their b's slot.
        assert sm[:, 1, 0].all()  # a0 (col 0) → l=1 (b1's slot)
        assert sm[:, 2, 1].all()  # a1 (col 1) → l=2 (b2's slot)
        assert sm[:, 0, 2].all()  # a2 (col 2) → l=0 (b0's slot)
        for li in range(3):
            assert sm[:, li, 3 + li].all()  # b-tokens at their own l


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
