"""Unit tests for `mergedna.nn.attention`."""

import pytest
import torch
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention, block_local_attn_mask

# ---------- block_local_attn_mask (gap A1) ----------


class TestBlockLocalMask:
    @pytest.mark.parametrize("seq_len,window", [(8, 4), (16, 4), (15, 4), (12, 8)])
    def test_block_structure(self, device, seq_len, window):
        m = block_local_attn_mask(seq_len, window, device=device)
        assert m.shape == (seq_len, seq_len)
        assert m.dtype == torch.bool
        # Diagonal is always True (a token attends to itself).
        assert m.diag().all()
        # Off-diagonal entries: True iff same window.
        for i in range(seq_len):
            for j in range(seq_len):
                expected = (i // window) == (j // window)
                assert bool(m[i, j]) == expected, f"mask[{i},{j}] mismatch (window={window})"

    def test_lru_cache_returns_same_tensor(self, device):
        a = block_local_attn_mask(8, 4, device=device)
        b = block_local_attn_mask(8, 4, device=device)
        assert a is b  # cached

    def test_dtype_param(self, device):
        m = block_local_attn_mask(8, 4, device=device, dtype=torch.float32)
        assert m.dtype == torch.float32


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
        # Same module called twice with different S — the cached helper must accommodate.
        D, W = 4, 4
        attn = BlockLocalSelfAttention(_make_mhsa(D, device=device), window_size=W).to(device)
        out1 = attn(torch.randn(1, 8, D, device=device))
        out2 = attn(torch.randn(1, 16, D, device=device))
        assert out1.shape == (1, 8, D)
        assert out2.shape == (1, 16, D)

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
