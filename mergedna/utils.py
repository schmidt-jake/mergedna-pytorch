"""Shared utility modules used across `mergedna`."""

import torch


class SinusoidalPE(torch.nn.Module):
    """Standard Vaswani-style sinusoidal positional encoding.

    Pluggable seam — drop in a different position-encoding Module (RoPE, ALiBi, learned PE) at
    `MergeDNA(pos_emb=...)` to swap the behavior without touching `MergeDNA._embed`. This Module
    is stateless: PE is recomputed per call using the input's shape, device, and dtype, so a
    single instance handles any sequence length.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the `(seq_len, d_model)` PE table for `x` of shape `(*, seq_len, d_model)`."""
        seq_len = x.size(-2)
        d_model = x.size(-1)
        device, dtype = x.device, x.dtype
        # Compute positions, frequencies, and angles in fp32 even when the caller is bf16/fp16:
        # bf16 has only 7 mantissa bits, so `arange(seq_len, dtype=bf16)` collides at positions
        # ≥ 256 and `pos * inv_freq` underflows for high-frequency channels at long N (paper
        # uses N=4096). Cast to caller dtype only at the end.
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(-1)  # (S, 1)
        i_half = torch.arange(d_model // 2, device=device, dtype=torch.float32)  # (D/2,)
        inv_freq = 10_000.0 ** (-2.0 * i_half / d_model)  # (D/2,)
        angles = pos * inv_freq  # (S, D/2)
        # Interleave sin/cos along the last dim: (S, D/2, 2) → (S, D). Avoids the strided
        # slice-assigns into an uninitialized buffer that the previous `torch.empty + pe[:, 0::2]=`
        # path used (graph-break hazard under torch.compile).
        return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2).to(dtype)


def init_weights(module: torch.nn.Module) -> None:
    """Initialize every parameter in `module`'s tree with transformer-pretraining defaults.

    Walks `module.apply(...)` once. For every visited submodule:

    1. **Leaf parametric modules** (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.RMSNorm`)
       get the GPT-2 / BERT / LLaMA standard init — truncated normal `N(0, 0.02)` on weights,
       zero on biases, `1.0` on norm scales. PyTorch's defaults (Kaiming-uniform on Linear,
       `N(0, 1)` on Embedding) aren't great for transformer pretraining; this overrides them.
    2. **Other modules** with a `reset_parameters` method get it called — that's the seam for
       custom inits (e.g. `MergeDNA.reset_parameters` fills `mask_embedding`).

    `apply` is post-order, so children run first and parents' `reset_parameters` can still
    override leaf inits if they want — this is how, e.g., `MergeDNA` could choose a different
    init for `embedder.weight` without touching the walker.
    """
    _StandardLeaf = torch.nn.Linear | torch.nn.Embedding | torch.nn.LayerNorm | torch.nn.RMSNorm

    @torch.no_grad()
    def _step(m: torch.nn.Module) -> None:
        if isinstance(m, _StandardLeaf):
            _apply_transformer_default(m)
            return  # don't also call Linear's Kaiming-uniform reset_parameters
        reset = getattr(m, "reset_parameters", None)
        if callable(reset):
            reset()

    module.apply(_step)


@torch.no_grad()
def _apply_transformer_default(module: torch.nn.Module) -> None:
    """Apply the GPT-2 / BERT / LLaMA standard init to a single leaf parametric module.

    Linear / Embedding weights: truncated normal `N(0, 0.02)` clipped at ±2σ.
    Linear biases: 0.
    LayerNorm / RMSNorm scale: 1; bias (LayerNorm only): 0.
    """
    if isinstance(module, torch.nn.Linear | torch.nn.Embedding):
        torch.nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, torch.nn.LayerNorm | torch.nn.RMSNorm):
        if module.weight is not None:
            torch.nn.init.ones_(module.weight)
        bias = getattr(module, "bias", None)  # RMSNorm has no bias; LayerNorm may
        if bias is not None:
            torch.nn.init.zeros_(bias)
