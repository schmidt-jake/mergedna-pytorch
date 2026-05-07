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

    Composition over inheritance. Per-token kwargs (e.g. `counts: (B..., S)`) and SDPA-shape
    masks (e.g. `attn_mask: (B..., 1, 1, S)`) pass through after a matching reshape so per-token
    side-channels stay aligned with the windowed sequence. Trailing partial windows are not
    supported — sequence length must be divisible by `window_size` (callers using variable-rate
    compression should size their merger schedule so the post-merge length stays a multiple of W).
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
        n_leading = len(B)
        num_windows = S // W
        # (B..., S, D) -> (B..., num_windows, W, D) -> ((B...)*num_windows, W, D).
        x_win = x.unflatten(-2, (num_windows, W))
        x_flat = x_win.flatten(0, -3)  # collapse (B..., num_windows) into a single batch axis
        # Reshape any per-token kwarg whose last dim equals S the same way so positional alignment
        # is preserved per-window. Handles both (B..., S) shapes (e.g. `counts`) and higher-rank
        # SDPA-mask shapes (B..., Hq, Sq, S): unflatten(-1, (num_windows, W)) puts num_windows at
        # position dim-2; we move it to be adjacent to the leading batch dims so the flatten
        # collapses (B..., num_windows) without disturbing the broadcast-singleton head/query dims.
        flat_kwargs = {}
        for key, value in attn_kwargs.items():
            if isinstance(value, torch.Tensor) and value.size(-1) == S:
                v = value.unflatten(-1, (num_windows, W))
                nw_pos = v.dim() - 2
                if nw_pos != n_leading:
                    v = v.movedim(nw_pos, n_leading)
                flat_kwargs[key] = v.flatten(0, n_leading)
            else:
                flat_kwargs[key] = value
        out_flat = self.attention(x_flat, **flat_kwargs)  # ((B...)*num_windows, W, D)
        return out_flat.unflatten(0, (*B, num_windows)).flatten(-3, -2)  # back to (B..., S, D)


class MultiHeadSelfAttention(torch.nn.Module):
    """Self-attention module with optional QK normalization and pluggable attention function."""

    def __init__(
        self,
        qkv_proj: torch.nn.Module,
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
        self.qkv_proj = qkv_proj
        qkv_linear = self._qkv_linear
        if qkv_linear.weight.size(0) != qkv_linear.weight.size(1) * 3:
            raise ValueError(
                f"The QKV projection has incorrect shape: {qkv_linear.weight.shape=}"
            )
        self.num_heads = num_heads
        self.attention = attention
        # Names of kwargs the attention fn accepts; lets callers blindly pass extras (e.g.
        # `counts` from `TransformerEncoder`'s proportional-attention thread) and have us drop
        # ones the underlying attention can't consume (e.g. SDPA doesn't accept `counts`).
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
    def _qkv_linear(self) -> torch.nn.Linear:
        """The inner `nn.Linear` of `qkv_proj`, used for shape introspection and Q/K re-init.

        `qkv_proj` may be an `nn.Linear` directly, or a small container (e.g. an `nn.Sequential`
        of a Pre-LN `RMSNorm` followed by the projection). We walk the module tree to locate the
        unique `nn.Linear` and reject ambiguous cases.
        """
        if isinstance(self.qkv_proj, torch.nn.Linear):
            return self.qkv_proj
        linears = [m for m in self.qkv_proj.modules() if isinstance(m, torch.nn.Linear)]
        if len(linears) != 1:
            raise ValueError(
                f"qkv_proj must contain exactly one nn.Linear, found {len(linears)}: "
                f"{self.qkv_proj}"
            )
        return linears[0]

    @property
    def embed_dim(self) -> int:
        """Total embedding dimension inferred from the QKV projection weight."""
        return self._qkv_linear.weight.size(1)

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
        weight = self._qkv_linear.weight.view(3, self.num_heads, self.head_dim, self.embed_dim)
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
