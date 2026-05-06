"""Unit tests for `mergedna.nn.transformer`."""

from typing import Any

import pytest
import torch
from mergedna.nn import merge as M
from mergedna.nn.transformer import TransformerEncoder, TransformerEncoderLayer

# ---------- stub submodules ----------


class _RecordingAttention(torch.nn.Module):
    """Returns ``Linear(x)`` and remembers the kwargs it was last called with."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(d, d)
        self.last_kwargs: dict[str, Any] | None = None

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.last_kwargs = kwargs
        return self.linear(x)


class _ZeroAttention(torch.nn.Module):
    """Returns zeros — useful for isolating the merge / MLP path."""

    def forward(self, x: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return torch.zeros_like(x)


class _ZeroMLP(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class _LinearAttn(torch.nn.Module):
    """Wraps a plain Linear so it can stand in for a self-attention sublayer."""

    def __init__(self, m: torch.nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return self.m(x)


def _make_layer(d: int, *, device: torch.device | None = None) -> TransformerEncoderLayer:
    layer = TransformerEncoderLayer(
        attention=_RecordingAttention(d),
        token_merger=M.Bipartite(),
        mlp=torch.nn.Linear(d, d),
        # Decoupled grouping projection at d' << D (gap A4, papers/DTEM_notes.md:49-52).
        merge_proj=torch.nn.Linear(d, max(d // 2, 1)),
    )
    if device is not None:
        layer = layer.to(device)
    return layer


# ---------- TransformerEncoderLayer ----------


class TestTransformerLayer:
    @pytest.mark.parametrize("batch", [(2,), (2, 3)])
    def test_shape(self, device, batch):
        N, D = 8, 4
        x = torch.randn(*batch, N, D, device=device)  # (*B, N, D)
        layer = _make_layer(D, device=device)
        out, sm = layer(x)
        # Bipartite halves N -> L = N // 2.
        assert out.shape == (*batch, N // 2, D)
        assert sm.shape == (*batch, N // 2, N)
        assert sm.dtype == torch.bool

    def test_forward_matches_manual_composition(self, device):
        """Pin the wiring: x -> +attn -> merge_proj -> token_merger -> merge -> +mlp."""
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)  # (B, N, D)
        attn_lin = torch.nn.Linear(D, D).to(device)
        proj = torch.nn.Linear(D, D).to(device)
        mlp = torch.nn.Linear(D, D).to(device)
        layer = TransformerEncoderLayer(
            attention=_LinearAttn(attn_lin),
            token_merger=M.Bipartite(),
            mlp=mlp,
            merge_proj=proj,
        ).to(device)

        out, sm = layer(x)

        x_post_attn = x + attn_lin(x)  # (B, N, D)
        expected_sm = M.Bipartite()(proj(x_post_attn))  # (B, L, N)
        merged = M.merge(x_post_attn, expected_sm)  # (B, L, D)
        expected_out = merged + mlp(merged)  # (B, L, D)
        torch.testing.assert_close(out, expected_out)
        torch.testing.assert_close(sm, expected_sm)

    def test_attn_kwargs_pass_through(self, device):
        """Layer-level kwargs must reach the attention sublayer verbatim."""
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        layer = _make_layer(D, device=device)
        sentinel = object()
        layer(x, foo=123, bar=sentinel)
        assert layer.attention.last_kwargs == {"foo": 123, "bar": sentinel}

    def test_returns_source_matrix_from_token_merger(self, device):
        """The returned source matrix is exactly what the token_merger produced."""
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        proj = torch.nn.Linear(D, D).to(device)
        layer = TransformerEncoderLayer(
            attention=_ZeroAttention(),
            token_merger=M.Bipartite(),
            mlp=_ZeroMLP(),
            merge_proj=proj,
        ).to(device)
        _, sm = layer(x)
        # With zeroed attention, x is unchanged before merge_proj.
        torch.testing.assert_close(sm, M.Bipartite()(proj(x)))

    def test_autograd(self, device):
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device, requires_grad=True)
        layer = _make_layer(D, device=device)
        out, _ = layer(x)
        out.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        # `merge_proj` is upstream of `Bipartite`'s argmax (non-differentiable), so it gets no grad.
        # Differentiable params (attention, mlp) must receive finite grads.
        for name, p in layer.named_parameters():
            if name.startswith("merge_proj."):
                continue
            assert p.grad is not None, f"no grad for {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        layer = _make_layer(D, device=device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out, sm = layer(x)
                assert out.shape == (2, N // 2, D)
                assert sm.shape == (2, N // 2, N)
                assert sm.dtype == torch.bool
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        layer = _make_layer(D, device=device)
        compiled = torch.compile(layer, fullgraph=True, dynamic=False, backend="eager")
        out_c, sm_c = compiled(x)
        out_e, sm_e = layer(x)
        torch.testing.assert_close(out_c, out_e)
        torch.testing.assert_close(sm_c, sm_e)


# ---------- merge_tokens=False no-op path (gap C2) ----------


class TestNoMergePath:
    """When merge_tokens=False the layer must NOT materialise a (*B, S, S) identity matrix."""

    def test_encoder_layer_returns_none_source_matrix(self, device):
        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        layer = _make_layer(D, device=device)
        out, sm = layer(x, merge_tokens=False)
        assert sm is None
        assert out.shape == (2, N, D)  # length preserved

    def test_decoder_handles_none_source_matrix(self, device):
        from mergedna.nn.transformer import TransformerDecoder, TransformerDecoderLayer

        D = 4
        x = torch.randn(2, 8, D, device=device)
        layer = TransformerDecoderLayer(
            attention=_LinearAttn(torch.nn.Linear(D, D).to(device)),
            mlp=torch.nn.Linear(D, D).to(device),
        )
        block = TransformerDecoder(layer=layer, num_layers=2).to(device)
        out = block(x, source_matrix=None)
        # No unmerge → length preserved at S = 8.
        assert out.shape == x.shape

    def test_encoder_no_merge_does_not_allocate_eye(self, device):
        # If we ever regress and materialise eye(N), the source_matrices list will hold tensors of
        # shape (B, N, N) instead of None. This test pins that contract.
        from mergedna.nn.transformer import TransformerEncoder

        N, D = 32, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=3).to(device)
        out, sms, _ = block(x, merge_tokens=False)
        assert out.shape == x.shape
        assert sms == [None, None, None]


# ---------- asymmetric encoder/decoder depths (gap A3) ----------


class TestAsymmetricDepths:
    """Decoder operates at fixed length and unmerges once — its depth is independent of the encoder's."""

    @pytest.mark.parametrize("enc_layers,dec_layers", [(2, 1), (4, 2), (1, 3)])
    def test_decoder_decoupled_from_encoder_depth(self, device, enc_layers, dec_layers):
        from mergedna.nn.transformer import (
            TransformerDecoder,
            TransformerDecoderLayer,
            TransformerEncoder,
        )

        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)
        enc = TransformerEncoder(layer=_make_layer(D), num_layers=enc_layers).to(device)
        dec = TransformerDecoder(
            layer=TransformerDecoderLayer(
                attention=_LinearAttn(torch.nn.Linear(D, D).to(device)),
                mlp=torch.nn.Linear(D, D).to(device),
            ),
            num_layers=dec_layers,
        ).to(device)

        z, sms, _ = enc(x)  # (2, L, D), [layer-wise S], counts
        # Compose layer-wise S into one cumulative (B, L, N) bool source matrix, mirroring
        # MergeDNA._compose_source_matrices.
        S = sms[0].float()
        for s in sms[1:]:
            S = s.float() @ S
        S = S.bool()
        out = dec(z, source_matrix=S)
        assert out.shape == (2, N, D)  # full unmerge to original length, regardless of dec_layers

    def test_no_source_matrix_runs_at_fixed_length(self, device):
        from mergedna.nn.transformer import TransformerDecoder, TransformerDecoderLayer

        D = 4
        x = torch.randn(2, 8, D, device=device)
        dec = TransformerDecoder(
            layer=TransformerDecoderLayer(
                attention=_LinearAttn(torch.nn.Linear(D, D).to(device)),
                mlp=torch.nn.Linear(D, D).to(device),
            ),
            num_layers=3,
        ).to(device)
        out = dec(x, source_matrix=None)
        assert out.shape == x.shape


# ---------- counts threading across modules (gaps B1 + B2) ----------


class TestCountsThreading:
    """Counts threading regression suite.

    `counts` must be returned by the encoder and accepted by the next module so proportional
    attention sees the right size past module boundaries.
    """

    def test_encoder_returns_counts_conserving_total_size(self, device):
        from mergedna.nn.transformer import TransformerEncoder

        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=2).to(device)
        _, _, counts = block(x)
        # Total weight is conserved: sum of per-token counts at output equals the original N.
        torch.testing.assert_close(counts.sum(dim=-1), torch.full((2,), float(N), device=device))

    def test_encoder_accepts_counts_input(self, device):
        from mergedna.nn.transformer import TransformerEncoder

        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=1).to(device)
        # If we pre-claim each input token represents 3 originals, total should be conserved at 3N.
        starting_counts = torch.full((2, N), 3.0, device=device)
        _, _, counts = block(x, counts=starting_counts)
        torch.testing.assert_close(counts.sum(dim=-1), torch.full((2,), float(3 * N), device=device))

    def test_encoder_no_merge_passes_counts_through(self, device):
        from mergedna.nn.transformer import TransformerEncoder

        N, D = 8, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=3).to(device)
        starting_counts = torch.full((2, N), 5.0, device=device)
        _, sms, counts = block(x, counts=starting_counts, merge_tokens=False)
        assert sms == [None, None, None]
        torch.testing.assert_close(counts, starting_counts)


# ---------- TransformerEncoder ----------


class TestTransformer:
    def test_shape_stacks_merging(self, device):
        # Each Bipartite layer halves N: 16 -> 8 -> 4.
        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)  # (B, N, D)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=2).to(device)
        out, sms, counts = block(x)
        assert out.shape == (2, N // 4, D)
        assert len(sms) == 2
        assert counts.shape == (2, N // 4)  # counts threaded out of the encoder (gap B1)

    def test_norm_is_applied(self, device):
        D = 4
        x = torch.randn(2, 8, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=1).to(device)
        out_no_norm, _, _ = block(x)

        class _AddOne(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1.0

        block.norm = _AddOne()
        out_with_norm, _, _ = block(x)
        torch.testing.assert_close(out_with_norm, out_no_norm + 1.0)

    def test_layers_are_independent_clones(self, device):
        D = 4
        block = TransformerEncoder(layer=_make_layer(D), num_layers=3).to(device)
        # `_get_clones` deep-copies, so each layer must own a distinct attention.linear weight tensor.
        weights = [layer.attention.linear.weight for layer in block.layers]
        for i in range(len(weights)):
            for j in range(i + 1, len(weights)):
                assert weights[i].data_ptr() != weights[j].data_ptr()

    def test_autograd(self, device):
        N, D = 16, 4
        x = torch.randn(2, N, D, device=device, requires_grad=True)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=2, norm=torch.nn.LayerNorm(D)).to(device)
        out, _, _ = block(x)
        out.sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        # `merge_proj` feeds Bipartite's argmax (non-differentiable) — skip those params.
        for name, p in block.named_parameters():
            if ".merge_proj." in name:
                continue
            assert p.grad is not None, f"no grad for {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"

    def test_amp_autocast(self, device, autocast_dtypes, subtests):
        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=2).to(device)
        for dtype in autocast_dtypes:
            with subtests.test(dtype=str(dtype)):
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out, _, _ = block(x)
                assert out.shape == (2, N // 4, D)
                assert torch.isfinite(out).all()

    def test_compile_no_graph_break(self, device):
        N, D = 16, 4
        x = torch.randn(2, N, D, device=device)
        block = TransformerEncoder(layer=_make_layer(D), num_layers=2).to(device)
        compiled = torch.compile(block, fullgraph=True, dynamic=False, backend="eager")
        out_c, _, _ = compiled(x)
        out_e, _, _ = block(x)
        torch.testing.assert_close(out_c, out_e)
