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
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(-1)  # (S, 1)
        i_half = torch.arange(d_model // 2, device=device, dtype=dtype)  # (D/2,)
        inv_freq = 10_000.0 ** (-2.0 * i_half / d_model)  # (D/2,)
        angles = pos * inv_freq  # (S, D/2)
        pe = torch.empty(seq_len, d_model, device=device, dtype=dtype)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        return pe


def init_weights(module: torch.nn.Module) -> None:
    """Initialize every parameter in `module`'s tree by calling `reset_parameters` post-order.

    Convention: each module is responsible for its **own** parameters and any `torch.nn.*`
    children whose default init it wants to override. PyTorch's built-in modules (`nn.Linear`,
    `nn.Embedding`, etc.) already have `reset_parameters`; our custom modules expose one when
    they have direct `nn.Parameter`s in their immediate scope or want to override a child's
    default init (e.g. `MergeDNA` overrides `embedder.weight`'s default `N(0, 1)`).

    The walk is post-order via `nn.Module.apply` — children's defaults run first, then a parent's
    `reset_parameters` runs and can override them. Modules without `reset_parameters` are
    skipped.
    """

    def _call(m: torch.nn.Module) -> None:
        reset = getattr(m, "reset_parameters", None)
        if callable(reset):
            reset()

    module.apply(_call)
