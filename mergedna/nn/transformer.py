from typing import Any

import torch

from mergedna.nn import merge


class TransformerLayer(torch.nn.Module):
    def __init__(self, attention: torch.nn.Module, token_merger: torch.nn.Module, mlp: torch.nn.Module) -> None:
        """NOTE: the attention and MLP modules must perform their own layer normalization."""
        super().__init__()
        self.attention = attention
        self.token_merger = token_merger
        self.mlp = mlp

    def forward(self, x: torch.Tensor, **attn_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attention(x, **attn_kwargs)
        source_matrix = self.token_merger(x)
        x = merge.merge(x, source_matrix)
        x = x + self.mlp(x)
        return x, source_matrix


class Transformer(torch.nn.Module):
    def __init__(self, layer: torch.nn.Module, num_layers: int, norm: torch.nn.Module | None = None) -> None:
        super().__init__()
        self.layers = torch.nn.modules.transformer._get_clones(layer, num_layers)
        self.norm = norm

    def forward(self, x: torch.Tensor, **attn_kwargs: Any) -> torch.Tensor:
        for layer in self.layers:
            x, source_matrix = layer(x, **attn_kwargs)
        if self.norm is not None:
            x = self.norm(x)
        return x
