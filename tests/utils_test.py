"""Unit tests for `mergedna.utils`."""

import math

import torch
from mergedna.utils import SinusoidalPE, init_weights


class TestInitWeights:
    def test_calls_reset_parameters_on_modules_that_have_it(self):
        # A simple Linear has reset_parameters; calling init_weights should re-init it.
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 4)
        before = m.weight.detach().clone()
        torch.manual_seed(1)  # change RNG state
        init_weights(m)
        after = m.weight
        assert not torch.equal(before, after)  # init_weights actually re-init'd it

    def test_skips_modules_without_reset_parameters(self):
        # SinusoidalPE has no parameters and no reset_parameters; init_weights must not error.
        m = SinusoidalPE()
        init_weights(m)  # no-op, must not raise

    def test_post_order_lets_parent_override_child(self):
        # Build a parent whose reset_parameters writes a sentinel to a Linear child's weight.
        # If init_weights is post-order (children first, parent last), the sentinel should
        # survive — i.e. the parent's override is what we read back.
        sentinel = 7.0

        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.Linear(2, 2)

            def reset_parameters(self):
                with torch.no_grad():
                    self.child.weight.fill_(sentinel)

        m = Parent()
        init_weights(m)
        assert torch.all(m.child.weight == sentinel), "parent override should win over child's default reset_parameters"

    def test_seed_deterministic(self):
        torch.manual_seed(42)
        a = torch.nn.Linear(8, 8)
        init_weights(a)
        torch.manual_seed(42)
        b = torch.nn.Linear(8, 8)
        init_weights(b)
        torch.testing.assert_close(a.weight, b.weight)
        torch.testing.assert_close(a.bias, b.bias)


class TestMergeDNAResetParameters:
    """Pins MergeDNA's `reset_parameters` overrides on `embedder.weight` and `mask_embedding`."""

    def _build_tiny_model(self, d_model: int = 32):
        # Inline construction to avoid pulling test fixtures; only need a model with the right
        # shape for reset_parameters to do its work.
        from mergedna.model import MergeDNA
        from mergedna.nn.attention import MultiHeadSelfAttention
        from mergedna.nn.merge import Bipartite
        from mergedna.nn.soft_merge import SoftBipartiteSTE
        from mergedna.nn.transformer import (
            TransformerDecoder,
            TransformerDecoderLayer,
            TransformerEncoder,
            TransformerEncoderLayer,
        )

        def _layer():
            return TransformerEncoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=2,
                    out_proj=torch.nn.Linear(d_model, d_model),
                ),
                token_merger=SoftBipartiteSTE(),
                mlp=torch.nn.Linear(d_model, d_model),
                merge_proj=torch.nn.Linear(d_model, 8),
            )

        def _dec_layer():
            return TransformerDecoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=2,
                    out_proj=torch.nn.Linear(d_model, d_model),
                ),
                mlp=torch.nn.Linear(d_model, d_model),
            )

        return MergeDNA(
            embedder=torch.nn.Embedding(4, d_model),
            local_encoder=TransformerEncoder(_layer(), num_layers=1),
            latent_encoder=TransformerEncoder(
                TransformerEncoderLayer(
                    attention=MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=2,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    token_merger=Bipartite(),
                    mlp=torch.nn.Linear(d_model, d_model),
                    merge_proj=torch.nn.Linear(d_model, 8),
                ),
                num_layers=1,
            ),
            latent_decoder=TransformerDecoder(_dec_layer(), num_layers=1),
            local_decoder=TransformerDecoder(_dec_layer(), num_layers=1),
        )

    def test_overrides_embedder_default(self):
        # nn.Embedding default init is N(0, 1) → empirical std ≈ 1.0. We override to N(0, 1/√D);
        # at D=32, std ≈ 0.177. After init_weights, embedder.weight should have std « 1.0.
        d_model = 32
        torch.manual_seed(0)
        model = self._build_tiny_model(d_model=d_model)
        init_weights(model)
        std = model.embedder.weight.std().item()
        expected = 1.0 / math.sqrt(d_model)
        # Loose bound: empirical std on a 4×32 sample is noisy. Just confirm we're well below
        # nn.Embedding's default and within ~3x of the expected value.
        assert std < 0.5, f"embedder.weight std {std} suggests default N(0, 1) wasn't overridden"
        assert expected / 3 < std < expected * 3

    def test_inits_mask_embedding(self):
        d_model = 32
        model = self._build_tiny_model(d_model=d_model)
        init_weights(model)
        # mask_embedding is allocated as torch.empty in __init__; init_weights must fill it
        # with finite values (no NaNs from uninitialised memory).
        assert torch.isfinite(model.mask_embedding).all()
        assert model.mask_embedding.abs().sum() > 0

    def test_seed_deterministic(self):
        torch.manual_seed(0)
        a = self._build_tiny_model()
        init_weights(a)
        torch.manual_seed(0)
        b = self._build_tiny_model()
        init_weights(b)
        for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters(), strict=True):
            assert n1 == n2
            torch.testing.assert_close(p1, p2)
