from collections.abc import Callable
from typing import Any

import torch

from mergedna.nn import merge


class TransformerEncoderLayer(torch.nn.Module):
    def __init__(
        self,
        attention: torch.nn.Module,
        token_merger: Callable[[torch.Tensor], torch.Tensor],
        mlp: torch.nn.Module,
        merge_proj: torch.nn.Module,
    ) -> None:
        """A MergeDNA-style transformer encoder layer that merges tokens between the attention and MLP sublayers.

        NOTE: the attention and MLP modules must perform their own layer normalization.
        """
        super().__init__()
        self.attention = attention
        self.token_merger = token_merger
        self.mlp = mlp
        self.merge_proj = merge_proj

    def forward(
        self, x: torch.Tensor, *, merge_tokens: bool = True, **attn_kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (*B, S, D)
        # Peek at `counts` (threaded by TransformerEncoder for proportional attention) and reuse it
        # as the per-input-token weights for the size-weighted merge — matches ToMe's combine rule
        # (`papers/ToMe_notes.md:73`). When `counts` isn't provided, weighted_mean with sizes=None
        # defaults to ones, equivalent to plain mean.
        sizes = attn_kwargs.get("counts")  # (*B, S) or None
        x = x + self.attention(x, **attn_kwargs)
        if merge_tokens:
            source_matrix = self.token_merger(self.merge_proj(x))  # (*B, L, S)
            x = merge.merge(x, source_matrix, sizes=sizes, reduce="weighted_mean")  # (*B, L, D)
        else:
            # No merging: return None so downstream merge / unmerge can short-circuit instead of
            # materialising a `(*B, S, S)` identity matrix per layer (matters at N≈4096).
            source_matrix = None
        x = x + self.mlp(x)
        return x, source_matrix


class TransformerDecoderLayer(torch.nn.Module):
    def __init__(self, attention: torch.nn.Module, mlp: torch.nn.Module) -> None:
        """A MergeDNA-style transformer decoder layer that unmerges tokens between the attention and MLP sublayers.

        NOTE: the attention and MLP modules must perform their own layer normalization.
        """
        super().__init__()
        self.attention = attention
        self.mlp = mlp

    def forward(self, x: torch.Tensor, source_matrix: torch.Tensor | None, **attn_kwargs: Any) -> torch.Tensor:
        if source_matrix is None:
            # Mirror of an encoder layer that didn't merge — attention runs at fixed length with no
            # proportional-attention `counts` adjustment, and unmerge is a no-op.
            x = x + self.attention(x, **attn_kwargs)
        else:
            # Pre-unmerge attention sees `x` of length L; each L-token spans `source_matrix.sum(-1)`
            # bases — that's the proportional-attention `counts` for ToMe's kernel.
            counts = source_matrix.float().sum(dim=-1).to(x.dtype)  # (*B, L)
            x = x + self.attention(x, counts=counts, **attn_kwargs)
            x = merge.unmerge(x, source_matrix)
        x = x + self.mlp(x)
        return x


class TransformerEncoder(torch.nn.Module):
    def __init__(self, layer: TransformerEncoderLayer, num_layers: int, norm: torch.nn.Module | None = None) -> None:
        super().__init__()
        self.layers = torch.nn.modules.transformer._get_clones(layer, num_layers)
        self.norm = norm

    def forward(
        self, x: torch.Tensor, *, merge_tokens: bool = True, **attn_kwargs: Any
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        # Running per-token counts so each layer's attention sees the proportional weight of its
        # inputs (used by ToMe `proportional_sdpa`; ignored by attention fns that don't accept it).
        *B, S, _ = x.shape
        counts = x.new_ones(*B, S)  # (*B, S); each input token represents one base initially.
        source_matrices: list[torch.Tensor | None] = []
        for layer in self.layers:
            x, source_matrix = layer(x, counts=counts, merge_tokens=merge_tokens, **attn_kwargs)
            source_matrices.append(source_matrix)
            # After this layer's merge, each output token represents the sum of its sources' counts.
            # When merging is disabled, `source_matrix` is None and counts pass through unchanged.
            if source_matrix is not None:
                counts = (source_matrix.float() @ counts.unsqueeze(-1).float()).squeeze(-1).to(x.dtype)
        if self.norm is not None:
            x = self.norm(x)
        return x, source_matrices


class TransformerDecoder(torch.nn.Module):
    def __init__(self, layer: TransformerDecoderLayer, num_layers: int, norm: torch.nn.Module | None = None) -> None:
        super().__init__()
        self.layers = torch.nn.modules.transformer._get_clones(layer, num_layers)
        self.norm = norm

    def forward(self, x: torch.Tensor, source_matrices: list[torch.Tensor], **attn_kwargs: Any) -> torch.Tensor:
        # First decoder layer unmerges with the *last* encoder layer's source matrix, etc.
        for layer, source_matrix in zip(self.layers, reversed(source_matrices), strict=True):
            x = layer(x, source_matrix, **attn_kwargs)
        if self.norm is not None:
            x = self.norm(x)
        return x
