from collections.abc import Callable
from typing import Any

import torch

from mergedna.nn import merge


class TransformerEncoderLayer(torch.nn.Module):
    def __init__(
        self,
        attention: torch.nn.Module,
        token_merger: Callable[..., torch.Tensor],
        mlp: torch.nn.Module,
        merge_proj: torch.nn.Module,
    ) -> None:
        """A MergeDNA-style transformer encoder layer that merges tokens between the attention and MLP sublayers.

        `token_merger(x, *, r=...)` should produce a `(*B, L, S)` source matrix; an optional
        `r` keyword is forwarded when the parent encoder passes a per-layer schedule.

        NOTE: the attention and MLP modules must perform their own layer normalization.
        """
        super().__init__()
        self.attention = attention
        self.token_merger = token_merger
        self.mlp = mlp
        self.merge_proj = merge_proj

    def forward(
        self,
        x: torch.Tensor,
        *,
        merge_tokens: bool = True,
        merger_r: int | None = None,
        num_protected_prefix: int = 0,
        **attn_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (*B, S, D)
        # Peek at `counts` (threaded by TransformerEncoder for proportional attention) and reuse it
        # as the per-input-token weights for the size-weighted merge — matches ToMe's combine rule
        # (ToMe https://arxiv.org/pdf/2210.09461 §2 "Token sizes"). When `counts` isn't provided,
        # weighted_mean with sizes=None defaults to ones, equivalent to plain mean.
        sizes = attn_kwargs.get("counts")  # (*B, S) or None
        x = x + self.attention(x, **attn_kwargs)
        # Skip merging when this layer's scheduled reduction is zero — keeps downstream
        # block-local attention's `S % W == 0` invariant intact when the global L target
        # concentrates the budget on a subset of layers.
        skip_merge = not merge_tokens or merger_r == 0
        if skip_merge:
            source_matrix = None
        else:
            merger_kwargs = {"r": merger_r} if merger_r is not None else {}
            # `num_protected_prefix > 0` carries non-mergeable prefix tokens (e.g. MergeDNA's
            # register tokens) — the merger only sees the data slice and we extend its source
            # matrix block-diagonally so prefix tokens pass through untouched. `merge.merge` then
            # uses the full source matrix and full sizes (registers always have count 1, so the
            # identity rows leave them unchanged).
            if num_protected_prefix > 0:
                proj = self.merge_proj(x[..., num_protected_prefix:, :])  # (*B, S - P, d')
                source_matrix_data = self.token_merger(proj, **merger_kwargs)  # (*B, L - P, S - P)
                source_matrix = merge.with_identity_prefix(
                    source_matrix_data, num_prefix=num_protected_prefix
                )  # (*B, L, S)
            else:
                source_matrix = self.token_merger(self.merge_proj(x), **merger_kwargs)  # (*B, L, S)
            x = merge.merge(x, source_matrix, sizes=sizes, reduce="weighted_mean")  # (*B, L, D)
        x = x + self.mlp(x)
        return x, source_matrix


class TransformerDecoderLayer(torch.nn.Module):
    def __init__(self, attention: torch.nn.Module, mlp: torch.nn.Module) -> None:
        """A standard transformer decoder layer that runs at fixed length.

        Unmerging from the encoder's source matrix happens once in the encapsulating
        `TransformerDecoder` *before* all layers, so layers refine the unmerged sequence at
        base resolution (paper's `Ẑ_N = Sᵀ Ẑ_L` then `X̂ = E_ζ(Ẑ_N)`; MergeDNA
        https://arxiv.org/pdf/2511.14806 §3). Decoder depth is decoupled from encoder depth.

        NOTE: the attention and MLP modules must perform their own layer normalization.
        """
        super().__init__()
        self.attention = attention
        self.mlp = mlp

    def forward(self, x: torch.Tensor, **attn_kwargs: Any) -> torch.Tensor:
        x = x + self.attention(x, **attn_kwargs)
        x = x + self.mlp(x)
        return x


class TransformerEncoder(torch.nn.Module):
    def __init__(self, layer: TransformerEncoderLayer, num_layers: int, norm: torch.nn.Module | None = None) -> None:
        super().__init__()
        self.layers = torch.nn.modules.transformer._get_clones(layer, num_layers)
        self.norm = norm

    def forward(
        self,
        x: torch.Tensor,
        *,
        counts: torch.Tensor | None = None,
        merge_tokens: bool = True,
        r_schedule: list[int] | None = None,
        num_protected_prefix: int = 0,
        **attn_kwargs: Any,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None], torch.Tensor]:
        """Run the encoder; thread `counts` through every layer's attention and merge.

        `counts` is the per-token "how many original positions does this token represent" used by
        ToMe's proportional attention (https://arxiv.org/pdf/2210.09461 §3 "Proportional
        Attention"). Caller may pass `counts` from an earlier module (so the latent encoder sees
        ≈2 instead of 1 after the local encoder compressed by half, etc.); when `None`, defaults
        to ones. The final cumulative `counts` is returned so the next module can continue the
        chain.

        Per-layer we build the proportional-attention bias `attn_mask = log(counts)` once and pass
        it through `attn_kwargs`; SDPA adds it pre-softmax. With initial counts = 1 the bias is
        zero (a no-op for the first encoder), and after each merge the cumulative counts re-shape
        the bias to match the new per-token sizes. Attention fns that don't accept `attn_mask`
        (none in this codebase) would have it filtered out by `MultiHeadSelfAttention`.

        `r_schedule` is an optional per-layer list of merge-reduction counts; when set, layer
        `l` calls its merger with `r=r_schedule[l]`. Mergers without an `r=` kwarg are
        unaffected. Length must equal the number of layers.

        `num_protected_prefix` carries through to each layer so the first `num_protected_prefix`
        positions of `x` are exempt from merging (they pass through every layer unchanged with
        their source-matrix rows being identity). Used by `MergeDNA` to protect register tokens
        from the latent encoder's AMTM merge step.
        """
        *B, S, _ = x.shape
        if counts is None:
            counts = x.new_ones(*B, S)  # (*B, S); each input token represents one base initially.
        if r_schedule is not None and len(r_schedule) != len(self.layers):
            raise ValueError(f"r_schedule length {len(r_schedule)} != num_layers {len(self.layers)}")
        source_matrices: list[torch.Tensor | None] = []
        for layer_idx, layer in enumerate(self.layers):
            merger_r = r_schedule[layer_idx] if r_schedule is not None else None
            # Proportional-attention bias from cumulative counts; broadcast over (head, query) axes.
            attn_mask = counts[..., None, None, :].log().to(x.dtype)
            x, source_matrix = layer(
                x,
                counts=counts,
                attn_mask=attn_mask,
                merge_tokens=merge_tokens,
                merger_r=merger_r,
                num_protected_prefix=num_protected_prefix,
                **attn_kwargs,
            )
            source_matrices.append(source_matrix)
            # After this layer's merge, each output token represents the sum of its sources' counts.
            # When merging is disabled, `source_matrix` is None and counts pass through unchanged.
            if source_matrix is not None:
                counts = (source_matrix.float() @ counts.unsqueeze(-1).float()).squeeze(-1).to(x.dtype)
        if self.norm is not None:
            x = self.norm(x)
        return x, source_matrices, counts


class TransformerDecoder(torch.nn.Module):
    def __init__(self, layer: TransformerDecoderLayer, num_layers: int, norm: torch.nn.Module | None = None) -> None:
        super().__init__()
        self.layers = torch.nn.modules.transformer._get_clones(layer, num_layers)
        self.norm = norm

    def forward(
        self,
        x: torch.Tensor,
        *,
        source_matrix: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Unmerge once with `source_matrix`, then run all decoder layers at the post-unmerge length.

        Per MergeDNA (https://arxiv.org/pdf/2511.14806 §3 skeleton diagram, "Latent Decoder →
        Ẑ_L → Unmerge: Ẑ_N = Sᵀ Ẑ_L → Local Decoder"), the unmerge operator runs *before* the
        decoder's local-attention blocks so they refine base-level details at the unmerged
        length, not at the compressed length.

        `source_matrix` has shape `(*B, L_out, L_in)` where `L_in == x.shape[-2]` and `L_out` is
        the post-unmerge length the layers operate at. When `None`, the decoder runs as a plain
        transformer at fixed length (no unmerge). Decoder depth is independent of how many
        encoder layers contributed to `source_matrix`.

        `counts` is the per-position effective size vector at length `L_out` (post-unmerge).
        Caller responsibility: under the paper's interpretation, `counts` post-unmerge is the
        *parent's* cumulative count for each child position when proportional attention should
        treat duplicates as still-grouped, or `None` when the layers operate at base resolution
        (each post-unmerge position is a singleton, log(1)=0, no bias). When `None`, no
        proportional-attention bias is applied.

        We build `attn_mask = log(counts)` once and pass through `attn_kwargs`; SDPA adds it
        pre-softmax (ToMe proportional attention).
        """
        # Unmerge first — layers operate at the post-unmerge length L_out per the paper's
        # skeleton (the unmerge is `Ẑ_N = Sᵀ Ẑ_L`, applied before E_ζ's local-attn blocks).
        x = merge.unmerge(x, source_matrix)
        if counts is not None:
            # Broadcast over (head, query) axes; counts is at the post-unmerge kv-length.
            attn_mask = counts[..., None, None, :].log().to(x.dtype)
            attn_kwargs = {**attn_kwargs, "counts": counts, "attn_mask": attn_mask}
        for layer in self.layers:
            x = layer(x, **attn_kwargs)
        if self.norm is not None:
            x = self.norm(x)
        return x
