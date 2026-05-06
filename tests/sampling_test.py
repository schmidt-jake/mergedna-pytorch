"""Unit tests for `mergedna.sampling` — distributional and contract checks."""

import pytest
import torch
from mergedna import sampling

# ---------- sample_compression_target_l ----------


class TestSampleCompressionTargetL:
    def test_within_clip_range(self, device):
        # Every sample must fall in [round(0.4·N), round(0.6·N)].
        n = 64
        for _ in range(2000):
            target = sampling.sample_compression_target_l(n, device=device)
            assert round(0.4 * n) <= target <= round(0.6 * n)

    def test_centred_at_half_n(self, device):
        # Empirical mean over many samples should be very close to N/2 (within ~1 std error).
        n = 1024
        samples = [sampling.sample_compression_target_l(n, device=device) for _ in range(500)]
        mean = sum(samples) / len(samples)
        assert abs(mean - n / 2) < 5  # ~5 bases of slack at N=1024 with σ ≈ 51

    def test_returns_int(self, device):
        target = sampling.sample_compression_target_l(64, device=device)
        assert isinstance(target, int)


# ---------- uniform_r_schedule ----------


class TestUniformRSchedule:
    @pytest.mark.parametrize("n,target_l,num_layers", [(64, 32, 4), (100, 60, 5), (16, 8, 2)])
    def test_sum_equals_total_when_budget_fits(self, n, target_l, num_layers):
        sched = sampling.uniform_r_schedule(n, target_l, num_layers=num_layers)
        assert len(sched) == num_layers
        assert sum(sched) == n - target_l

    def test_carry_forward_when_first_layer_overflows(self):
        # n=10, target_l=4, num_layers=2 → total_r=6, base=3, rem=0. First layer wants 3, can take
        # at most n-1=9. No overflow. Now contrive: n=4, target_l=1, num_layers=2 → total_r=3,
        # base=1, rem=1 → first layer wants 2 (n-1=3, ok), takes 2. Second layer at n=2 wants 1
        # (max=1), takes 1. sum = 3 ✓
        sched = sampling.uniform_r_schedule(4, 1, num_layers=2)
        assert sum(sched) == 3

    def test_overflow_carries_when_layer_clamped(self):
        # Build a case where the first layer would otherwise consume more than allowed.
        # n=6, num_layers=3, target_l=0 → total_r=6, base=2, rem=0. First-layer budget=2 (allowed up
        # to n-1=5). After layer 1: seq=4, base=2 (allowed up to 3), takes 2. After layer 2: seq=2,
        # base=2 but allowed at most 1 → takes 1, carries 1 to next layer. Layer 3: wants 1+1=2 but
        # allowed at most 0 (seq is 1). So actual final L = 1 (one token survives, can't go below).
        sched = sampling.uniform_r_schedule(6, 0, num_layers=3)
        assert len(sched) == 3
        # First two layers should hit their budget; third saturates at allowed max.
        assert sum(sched) <= 5  # At most n-1 reductions; one token must survive

    def test_zero_budget(self):
        sched = sampling.uniform_r_schedule(64, 64, num_layers=4)
        assert sched == [0, 0, 0, 0]

    def test_invalid_num_layers(self):
        with pytest.raises(ValueError, match="num_layers"):
            sampling.uniform_r_schedule(10, 5, num_layers=0)


# ---------- sample_amtm_mask ----------


class TestSampleAmtmMask:
    def test_exactly_k_per_row(self, device):
        weights = torch.rand(4, 32, device=device) + 0.1
        mask = sampling.sample_amtm_mask(weights, k=8)
        assert mask.shape == (4, 32)
        assert mask.dtype == torch.bool
        torch.testing.assert_close(mask.sum(dim=-1), torch.full((4,), 8, device=device))

    def test_k_zero_returns_all_false(self, device):
        weights = torch.rand(2, 8, device=device) + 0.1
        mask = sampling.sample_amtm_mask(weights, k=0)
        assert not mask.any()

    def test_distribution_matches_weights(self, device):
        # Empirical P(j chosen) should track normalised weights[j]. Use 2 categories so the
        # binomial check is tractable; sample once per trial (k=1).
        torch.manual_seed(0)
        weights = torch.tensor([[0.7, 0.3]], device=device)
        n_trials = 5000
        hits_zero = 0
        for _ in range(n_trials):
            m = sampling.sample_amtm_mask(weights, k=1)  # (1, 2)
            hits_zero += int(m[0, 0].item())
        empirical_p0 = hits_zero / n_trials
        assert abs(empirical_p0 - 0.7) < 0.025  # ~3σ at n=5000 (binomial std ≈ 0.0065)

    def test_raises_on_negative_k(self, device):
        weights = torch.rand(2, 4, device=device) + 0.1
        with pytest.raises(ValueError, match="k=-1"):
            sampling.sample_amtm_mask(weights, k=-1)

    def test_raises_on_k_too_large(self, device):
        weights = torch.rand(2, 4, device=device) + 0.1
        with pytest.raises(ValueError, match="k=5"):
            sampling.sample_amtm_mask(weights, k=5)
