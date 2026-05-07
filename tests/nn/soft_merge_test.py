"""Unit tests for `mergedna.nn.soft_merge`."""

import pytest
import torch
from mergedna.nn import merge as M
from mergedna.nn.soft_merge import SoftBipartiteSTE, soft_grouping

# ---------- soft_grouping correctness ----------


class TestSoftGrouping:
    def test_zero_r_returns_zeros(self, device):
        scores = torch.randn(2, 4, 4, device=device)
        out = soft_grouping(scores, r=0)
        torch.testing.assert_close(out, torch.zeros_like(scores))

    def test_output_in_unit_interval(self, device):
        scores = torch.randn(2, 4, 4, device=device)
        out = soft_grouping(scores, r=2)
        assert (out >= 0).all() and (out <= 1.0 + 1e-5).all()

    def test_row_mass_clipped_to_one(self, device):
        # After the stop-grad clip, each A-row's outbound mass must be ≤ 1.
        scores = torch.randn(2, 8, 4, device=device)
        out = soft_grouping(scores, r=10, tau=0.5)  # r > A so mass would otherwise exceed 1
        row_mass = out.sum(dim=-1)
        assert (row_mass <= 1.0 + 1e-5).all()

    def test_low_tau_concentrates_to_argmax(self, device):
        # As tau → 0, each iteration should select essentially one A→B edge with high confidence.
        scores = torch.tensor(
            [[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]],
            device=device,
        )  # (1, 2, 3)
        out = soft_grouping(scores, r=2, tau=0.01)
        # A=0 should pick B=0; A=1 should pick B=1; both with mass ≈ 1.
        assert out[0, 0, 0] > 0.99
        assert out[0, 1, 1] > 0.99

    def test_distinct_selections_under_low_tau(self, device):
        # Two A-rows with the same scores should still pick distinct B-cols across iterations.
        scores = torch.tensor([[[1.0, 0.999, 0.5], [1.0, 0.999, 0.5]]], device=device)
        out = soft_grouping(scores, r=2, tau=0.05)
        # Each A-row's mass is concentrated on a single B-col, but suppression should drive
        # each iteration to a different col across all rows. Verify that the column-sums of
        # the iteration totals don't all collapse onto one B-col.
        col_mass = out.sum(dim=-2)  # (1, 3)
        # At least two B-cols receive non-trivial mass.
        assert (col_mass > 0.1).sum() >= 2

    def test_gradient_flows_through_scores(self, device):
        # Gradient flows through scores for the entries that drive the picked A→B edges.
        # Entries belonging to A-rows that don't get selected may legitimately have zero
        # gradient (their suppression term log(1−ε) has tiny derivative). What we care about
        # is that the overall gradient is finite and non-trivial.
        scores = torch.randn(2, 4, 4, device=device, requires_grad=True)
        out = soft_grouping(scores, r=2)
        out.sum().backward()
        assert scores.grad is not None
        assert torch.isfinite(scores.grad).all()
        assert scores.grad.abs().sum() > 0, "no gradient flowed through soft_grouping"

    def test_compile_no_graph_break(self, device):
        scores = torch.randn(2, 4, 4, device=device)

        def _run(s: torch.Tensor) -> torch.Tensor:
            return soft_grouping(s, r=2)

        compiled = torch.compile(_run, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(compiled(scores), _run(scores))


# ---------- SoftBipartiteSTE: hard forward + soft backward ----------


class TestSoftBipartiteSTE:
    def test_forward_matches_hard_bipartite(self, device):
        # Under STE the float source matrix equals the bool source matrix at forward (numerically).
        torch.manual_seed(0)
        x = torch.randn(2, 8, 4, device=device)
        soft = SoftBipartiteSTE(r=2)
        hard = M.Bipartite(r=2)
        soft_sm = soft(x)
        hard_sm = hard(x)
        torch.testing.assert_close(soft_sm.bool(), hard_sm)

    def test_shape(self, device):
        x = torch.randn(2, 8, 4, device=device)
        sm = SoftBipartiteSTE()(x)  # default r=None → halve via Bipartite
        assert sm.shape == (2, 4, 8)

    def test_gradient_flows_through_x(self, device):
        # The whole point: gradients flow through the merge_proj features (here: x itself).
        x = torch.randn(2, 8, 4, device=device, requires_grad=True)
        sm = SoftBipartiteSTE(r=2)(x)
        # Use the source matrix in a downstream weighted_mean so a loss on the merged features
        # back-propagates through both selection (soft_e) and aggregation (merge).
        merged = M.merge(x, sm.detach().bool(), sizes=None, reduce="weighted_mean")
        # Multiply by sm.sum() so x's gradient also receives the soft-selection signal.
        loss = merged.sum() + sm.sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    @pytest.mark.parametrize("r", [None, 1, 3])
    def test_r_parameter(self, device, r):
        x = torch.randn(2, 8, 4, device=device)
        sm = SoftBipartiteSTE(r=r)(x)
        # Hard bipartite output length: r=None → Sb=4; r=k → Sa+Sb-k = 8-k.
        expected_L = 4 if r is None else 8 - r
        assert sm.shape == (2, expected_L, 8)


# ---------- LocalSoftSTE: windowed analogue ----------


from mergedna.nn.merge import LocalBipartite  # noqa: E402  (test-local import for parity check)
from mergedna.nn.soft_merge import LocalSoftSTE  # noqa: E402


class TestLocalSoftSTE:
    def test_forward_matches_local_bipartite(self, device):
        # Same RNG seed → same per-window BSM merger → STE float numerically equal to bool source.
        # Forward must use BSM (alternating A=even/B=odd partition) so it matches the STE
        # backward's per-window soft grouping; using a non-BSM merger here would misattribute
        # gradient through `merge_proj`.
        torch.manual_seed(0)
        x = torch.randn(2, 16, 4, device=device)
        soft = LocalSoftSTE(window_size=4)
        torch.manual_seed(0)
        hard_sm_soft = soft(x, r=4).bool()
        torch.manual_seed(0)
        hard_sm = LocalBipartite(window_size=4)(x, r=4)
        torch.testing.assert_close(hard_sm_soft, hard_sm)

    def test_gradient_flows_through_x(self, device):
        # Driving check: x.grad must be non-zero so any upstream merge_proj sees signal.
        x = torch.randn(2, 16, 4, device=device, requires_grad=True)
        sm = LocalSoftSTE(window_size=4)(x, r=4)
        sm.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0

    @pytest.mark.parametrize("r", [1, 4, 7])
    def test_output_length_matches_hard(self, device, r):
        # Per-window-r semantics (paper-faithful BSM-per-window): each of `num_windows`
        # windows loses `per_window_r = r // num_windows` tokens, so total reduction
        # is `per_window_r * num_windows` (≤ r). r=1 with num_windows=4 → no reduction;
        # r=7 with num_windows=4 → per_window_r=1 → reduction of 4.
        x = torch.randn(2, 16, 4, device=device)
        sm = LocalSoftSTE(window_size=4)(x, r=r)
        num_windows = 16 // 4
        per_window_r = r // num_windows
        expected_L = 16 - per_window_r * num_windows
        assert sm.shape == (2, expected_L, 16)

    def test_partial_window_handled(self, device):
        # S = 18, W = 4 → 4 full windows + 2 trailing tokens; trailing get no soft gradient but
        # forward must still produce a valid source matrix and shape.
        x = torch.randn(1, 18, 4, device=device, requires_grad=True)
        sm = LocalSoftSTE(window_size=4)(x, r=4)
        assert sm.shape == (1, 14, 18)
        sm.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
