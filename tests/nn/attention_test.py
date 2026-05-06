"""Unit tests for `mergedna.nn.attention`."""

import pytest
import torch
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention

# ---------- BlockLocalSelfAttention wrapper ----------


def _make_mhsa(d: int, num_heads: int = 2, *, device=None) -> MultiHeadSelfAttention:
    mhsa = MultiHeadSelfAttention(
        qkv_proj=torch.nn.Linear(d, d * 3),
        num_heads=num_heads,
        out_proj=torch.nn.Linear(d, d),
    )
    if device is not None:
        mhsa = mhsa.to(device)
    return mhsa


class TestBlockLocalSelfAttention:
    def test_output_shape(self, device):
        D, S, W = 8, 16, 4
        x = torch.randn(2, S, D, device=device)
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        out = attn(x)
        assert out.shape == (2, S, D)

    def test_gradient_locality(self, device):
        # Perturbing a token in window 0 must NOT affect the output of a token in window 2 — that
        # is the whole point of windowed attention.
        D, S, W = 4, 12, 4  # 3 windows of size 4
        torch.manual_seed(0)
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        attn.eval()
        x = torch.randn(1, S, D, device=device)
        out_baseline = attn(x.clone())
        # Perturb a token in window 0:
        x_perturbed = x.clone()
        x_perturbed[0, 1] += 1.0
        out_perturbed = attn(x_perturbed)
        # Window 2 (indices 8-11) should be identical:
        torch.testing.assert_close(out_baseline[0, 8:12], out_perturbed[0, 8:12])
        # Window 0 (indices 0-3) should differ:
        assert not torch.allclose(out_baseline[0, 0:4], out_perturbed[0, 0:4])

    def test_handles_varying_seq_len(self, device):
        # Same module called twice with different S — both must be divisible by window_size.
        D, W = 4, 4
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        out1 = attn(torch.randn(1, 8, D, device=device))
        out2 = attn(torch.randn(1, 16, D, device=device))
        assert out1.shape == (1, 8, D)
        assert out2.shape == (1, 16, D)

    def test_raises_on_non_divisible_seq_len(self, device):
        D, W = 4, 4
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        with pytest.raises(ValueError, match="divisible by window_size"):
            attn(torch.randn(1, 7, D, device=device))

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        D, S, W = 4, 8, 4
        x = torch.randn(2, S, D, device=device)
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = attn(x)
                assert out.shape == (2, S, D)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        D, S, W = 4, 8, 4
        x = torch.randn(2, S, D, device=device)
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        compiled = torch.compile(attn, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(compiled(x), attn(x))
