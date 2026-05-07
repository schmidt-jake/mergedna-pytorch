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


class BlockLocalSelfAttention(torch.nn.Module):
    """Wraps a self-attention module to attend within non-overlapping windows of size W.

    Reshape-based: each window becomes its own batch element via
    `x.unflatten(-2, (-1, window_size))` → `(B..., num_windows, W, D)`, flattened to
    `(B... * num_windows, W, D)` so the wrapped attention runs ordinary length-W self-attention
    per window. No attention mask required, and compute is O(S·W) instead of the O(S²) a
    block-diagonal-mask path would incur.

    Composition over inheritance. Other kwargs (e.g. `counts` for `proportional_sdpa`) pass
    through after a matching reshape so per-token side-channels stay aligned with the windowed
    sequence. Trailing partial windows are not supported — sequence length must be divisible by
    `window_size` (callers using variable-rate compression should size their merger schedule so
    the post-merge length stays a multiple of W).
    """

    def __init__(self, attention: torch.nn.Module, window_size: int) -> None:
        super().__init__()
        self.attention = attention
        self.window_size = window_size

    def forward(self, x: torch.Tensor, **attn_kwargs) -> torch.Tensor:
        *B, S, _ = x.shape
        W = self.window_size
        if S % W != 0:
            raise ValueError(f"sequence length {S} must be divisible by window_size {W}")
        # (B..., S, D) -> (B..., num_windows, W, D) -> ((B...)*num_windows, W, D).
        x_win = x.unflatten(-2, (-1, W))
        x_flat = x_win.flatten(0, -3)  # collapse (B..., num_windows) into a single batch axis
        # Reshape any per-token kwargs (e.g. `counts`: (B..., S)) the same way so positional
        # alignment is preserved per-window. Side-channel kwargs the wrapped attention can't
        # consume are dropped by `MultiHeadSelfAttention` already.
        flat_kwargs = {}
        for key, value in attn_kwargs.items():
            if isinstance(value, torch.Tensor) and value.dim() >= 1 and value.size(-1) == S:
                flat_kwargs[key] = value.unflatten(-1, (-1, W)).flatten(0, -2)
            else:
                flat_kwargs[key] = value
        out_flat = self.attention(x_flat, **flat_kwargs)  # ((B...)*num_windows, W, D)
        return out_flat.unflatten(0, (*B, S // W)).flatten(-3, -2)  # back to (B..., S, D)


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
        """Override the Q and K projections with variance-preserving init.

        `init_weights` applies the GPT-2 / BERT standard truncated `N(0, 0.02)` to all Linear
        weights as the leaf-level pass; this method runs at the parent (MHSA) level afterwards
        and re-inits Q and K specifically to `N(0, sqrt(2 / (D + E_h)))` — Glorot/Xavier with
        the dot-product-attention scaling. V, `out_proj`, and biases keep the leaf defaults.

        Reference: https://pi-tau.github.io/posts/transformer/#multi-head-attention-layer
        """
        std = math.sqrt(2 / (self.embed_dim + self.head_dim))
        # qkv_proj.weight is laid out (3, num_heads, head_dim, embed_dim) along the output dim.
        # Reshape and target Q (index 0) and K (index 1) only; V (index 2) stays as the leaf init.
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
