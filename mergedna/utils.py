"""Shared utility modules used across `mergedna`."""

import torch


class SinusoidalPE(torch.nn.Module):
    """Standard Vaswani-style sinusoidal positional encoding (`papers/MergeDNA_notes.md` §4).

    Pluggable seam — drop in a different position-encoding Module (RoPE, ALiBi, learned PE) at
    `MergeDNA(pos_emb=...)` to swap the behaviour without touching `MergeDNA._embed`. This Module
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
