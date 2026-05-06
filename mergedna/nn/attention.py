import functools
import inspect
import math
from collections.abc import Callable

import torch

# Python-introspectable signatures aren't available for some C builtins (e.g. SDPA), so we fall
# back to a hand-maintained map of {fn -> kwarg names it accepts}. Only attention fns that may
# legitimately receive extra kwargs from MergeDNA need entries here; the default empty set drops
# all extras.
_BUILTIN_ATTN_PARAMS: dict = {
    torch.nn.functional.scaled_dot_product_attention: frozenset(
        {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
    ),
}


@functools.lru_cache(maxsize=128)
def block_local_attn_mask(
    seq_len: int,
    window_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """Block-local attention mask: True where positions `i` and `j` share a window.

    Returns a `(seq_len, seq_len)` bool tensor. Position `i` may attend to position `j` iff
    `i // window_size == j // window_size`. Trailing tokens in a partial last window can only
    attend to each other. The mask is `lru_cache`-keyed on `(seq_len, window_size, device,
    dtype)`, so threading it through every layer of a stacked module is free after the first
    call. Used by the local encoder/decoder per `papers/MergeDNA_notes.md:60, 95, 119`.
    """
    idx = torch.arange(seq_len, device=device)
    return ((idx.unsqueeze(-1) // window_size) == (idx.unsqueeze(0) // window_size)).to(dtype)


class BlockLocalSelfAttention(torch.nn.Module):
    """Wraps a self-attention module so each call builds a window-local `attn_mask`.

    Composition over inheritance — see `.claude/CLAUDE.md`. The wrapped attention must accept
    `attn_mask` (the standard SDPA path); other kwargs (e.g. `counts` for `proportional_sdpa`)
    pass through untouched. Sequence length can vary across calls (variable-rate compression),
    and the cached mask helper covers that.
    """

    def __init__(self, attention: torch.nn.Module, window_size: int) -> None:
        super().__init__()
        self.attention = attention
        self.window_size = window_size

    def forward(self, x: torch.Tensor, **attn_kwargs) -> torch.Tensor:
        seq_len = x.size(-2)
        attn_kwargs.setdefault(
            "attn_mask",
            block_local_attn_mask(seq_len, self.window_size, device=x.device, dtype=torch.bool),
        )
        return self.attention(x, **attn_kwargs)


def proportional_sdpa(
    q: torch.Tensor,  # (..., Hq, Sq, Eq)
    k: torch.Tensor,  # (..., Hkv, Skv, Eq)
    v: torch.Tensor,  # (..., Hkv, Skv, Ev)
    counts: torch.Tensor | None = None,  # (..., Skv); None = no merging history (ones).
    scale: float | None = None,
) -> torch.Tensor:
    """Proportional attention kernel from ToMe.

    `counts[..., j]` is how many original tokens have been merged into key/value position `j`;
    proportional attention adds `log(counts)` to the pre-softmax logits to compensate. When
    `counts` is `None` (e.g. attention before any merging has happened), this reduces to standard
    scaled dot-product attention.
    """
    if scale is None:
        scale = math.sqrt(q.size(-1))
    logits = (q @ k.mT) / scale  # (..., H, Sq, Skv)
    if counts is not None:
        # counts: (..., Skv) -> broadcast over the head and query-position axes.
        logits = logits + counts[..., None, None, :].log()
    scores = logits.softmax(dim=-1)
    return scores @ v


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
        # Names of kwargs the attention fn accepts; lets callers blindly pass extras (e.g. `counts`
        # for proportional_sdpa) and have us drop ones the underlying attention can't consume.
        try:
            self._attn_param_names = frozenset(inspect.signature(attention).parameters)
        except (ValueError, TypeError):
            self._attn_param_names = _BUILTIN_ATTN_PARAMS.get(attention, frozenset())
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
        """Compute self-attention; extra kwargs accepted by the attention fn are forwarded."""
        q, k, v = self.project_qkv(x)
        # Drop any kwargs the underlying attention function doesn't accept (e.g. `counts` when the
        # attention is plain SDPA).
        attn_kwargs = {k_: v_ for k_, v_ in attn_kwargs.items() if k_ in self._attn_param_names}
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        out = self.attention(q, k, v, **attn_kwargs)
        out = self.project_out(out)
        out = self.dropout(out)
        return out
