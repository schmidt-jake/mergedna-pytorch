import math
from collections.abc import Callable

import torch


class MultiHeadSelfAttention(torch.nn.Module):
    """Self-attention module with optional QK normalization and pluggable attention function."""

    def __init__(
        self,
        qkv_proj: torch.nn.Linear,
        num_heads: int,
        out_proj: torch.nn.Module,
        q_norm: torch.nn.Module | None = None,
        k_norm: torch.nn.Module | None = None,
        attention: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
        ] = torch.nn.functional.scaled_dot_product_attention,
        dropout: float = 0.0,
    ):
        super().__init__()
        if qkv_proj.weight.size(0) != qkv_proj.weight.size(1) * 3:
            raise ValueError(f"The QKV projection has incorrect shape: {qkv_proj.weight.shape=}")
        self.qkv_proj = qkv_proj
        self.num_heads = num_heads
        self.attention = attention
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.out_proj = out_proj
        if self.embed_dim % num_heads != 0:
            raise ValueError(f"{num_heads=} must divide {self.embed_dim=}")
        self.dropout = torch.nn.Dropout(dropout)

    @property
    def embed_dim(self) -> int:
        """Total embedding dimension inferred from the QKV projection weight."""
        return self.qkv_proj.weight.size(1)

    @property
    def head_dim(self) -> int:
        """Per-head embedding dimension."""
        return self.embed_dim // self.num_heads

    def reset_parameters(self) -> None:
        """Initialize Q and K projection weights for variance-preserving attention.

        Uses a normal distribution with std = sqrt(2 / (fan_in + fan_out)) where
        fan_in is the embedding dimension and fan_out is the per-head dimension.
        The weights are laid out in qkv_proj with (3, num_heads, head_dim) along the
        output dimension, so we reshape and target Q (index 0) and K (index 1).

        Reference: https://pi-tau.github.io/posts/transformer/#multi-head-attention-layer
        """
        # NOTE: this hasn't been tested when qkv_proj.weight is a DTensor.
        std = math.sqrt(2 / (self.embed_dim + self.head_dim))
        weight = self.qkv_proj.weight.view(3, self.num_heads, self.head_dim, self.embed_dim)
        torch.nn.init.normal_(weight[0], std=std)  # Q
        torch.nn.init.normal_(weight[1], std=std)  # K

    def project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project input and return separate (B, H, S, E) Q, K, V tensors.

        Uses an outer-dim ``3`` layout so ``unbind`` yields three views with
        identical, SDPA-friendly strides — this avoids the Inductor layout
        conflict caused by the older ``unflatten + transpose + unbind(-2)`` path.
        """
        B, S, _ = x.shape
        qkv = self.qkv_proj(x)  # (B, S, E*3)
        qkv = qkv.view(B, S, 3, self.num_heads, self.head_dim)  # (B, S, 3, H, E_h)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, E_h)
        q, k, v = qkv.unbind(dim=0)  # (B, H, S, E_h)
        return q, k, v

    @staticmethod
    def merge_heads(attn_output: torch.Tensor) -> torch.Tensor:
        """Concatenate heads: (B, H, S, E) -> (B, S, D)."""
        attn_output = attn_output.transpose(1, 2)  # (B, S, H, E)
        attn_output = attn_output.flatten(start_dim=2)  # (B, S, D)
        return attn_output

    def project_out(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Merge heads and apply the output projection."""
        attn_output = self.merge_heads(attn_output)
        attn_output = self.out_proj(attn_output)
        return attn_output

    @torch.compiler.nested_compile_region
    def forward(self, x: torch.Tensor, **attn_kwargs) -> torch.Tensor:
        """Compute self-attention; extra kwargs are forwarded to the attention function."""
        q, k, v = self.project_qkv(x)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        out = self.attention(q, k, v, **attn_kwargs)
        out = self.project_out(out)
        out = self.dropout(out)
        return out
