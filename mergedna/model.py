"""The full MergeDNA model: local encoder -> latent encoder -> latent decoder -> local decoder."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from mergedna import sampling
from mergedna.nn import merge as merge_ops
from mergedna.utils import SinusoidalPE


class MergeDNA(torch.nn.Module):
    def __init__(
        self,
        embedder: torch.nn.Embedding,
        local_encoder: torch.nn.Module,
        latent_encoder: torch.nn.Module,
        latent_decoder: torch.nn.Module,
        local_decoder: torch.nn.Module,
        *,
        pos_emb: torch.nn.Module | None = None,
        head: torch.nn.Module | None = None,
        r_align: int = 1,
        num_register_tokens: int = 0,
    ):
        """Initialize the MergeDNA hierarchical autoencoder.

        `pos_emb`: Module mapping `(*, S, D) → (S, D)` positional encoding. Defaults to
        `SinusoidalPE()` (standard Vaswani sinusoidal). Pluggable seam for RoPE / ALiBi /
        learned PE.

        `head`: optional Module mapping `(*, S, D) → (*, S, V)` output logits. When `None`
        (default), the model ties output to `embedder.weight` directly via `z @ embedder.weight.T`
        in `_decode` — no extra parameters, no submodule registration. Pass a Module
        (e.g. `nn.Linear(D, V)`) to learn independent output parameters.

        `r_align`: rounds each local-encoder layer's reduction count down to a multiple of this
        value. Defaults to 1 (no alignment). Set to the local encoder's window size when its
        attention is block-local — `BlockLocalSelfAttention` requires `S % window_size == 0`.

        `num_register_tokens`: number of learnable register tokens (Vision Transformers Need
        Registers, https://arxiv.org/abs/2309.16588). Prepended at the latent-encoder boundary
        — they participate in latent-encoder global attention and the AMTM merge step but
        cannot be merged (the latent encoder threads `num_protected_prefix=num_register_tokens`
        and the source matrix is extended block-diagonally with an identity prefix). Stripped
        before the local decoder so the differentiable tokenizer (local encoder/decoder) is
        unaffected. Must be non-negative; defaults to 0 (disabled — no parameter is registered).

        After construction, call `mergedna.utils.init_weights(model)` to apply transformer-
        pretraining-standard init (truncated normal `N(0, 0.02)` on Linear/Embedding weights,
        zeros on Linear biases, ones on RMSNorm/LayerNorm scales) plus any module-specific
        overrides via `reset_parameters`. Without that call, parameters fall back to PyTorch's
        per-module defaults (Kaiming-uniform on Linear, `N(0, 1)` on Embedding) which are
        suboptimal for transformer pretraining.
        """
        super().__init__()
        if num_register_tokens < 0:
            raise ValueError(f"num_register_tokens must be non-negative, got {num_register_tokens}")
        self.embedder = embedder
        self.pos_emb = pos_emb if pos_emb is not None else SinusoidalPE()
        self.head = head  # None ⇒ tie to embedder.weight in `_decode`
        self.local_encoder = local_encoder
        self.latent_encoder = latent_encoder
        self.latent_decoder = latent_decoder
        self.local_decoder = local_decoder
        self.r_align = r_align
        self.num_register_tokens = num_register_tokens
        # Learnable [MASK] embedding for AMTM. Kept separate from the base vocabulary so the
        # default tied head emits A/C/G/T logits only. Allocated empty here; filled in
        # `reset_parameters`, which is invoked by `mergedna.utils.init_weights`.
        self.mask_embedding = torch.nn.Parameter(torch.empty(embedder.embedding_dim))
        # Learnable register tokens, prepended at the latent boundary. Kept as `None` (rather
        # than an empty Parameter) when disabled — keeps state_dict clean and avoids edge cases
        # in cat / expand on a zero-sized tensor.
        if num_register_tokens > 0:
            self.register_tokens = torch.nn.Parameter(torch.empty(num_register_tokens, embedder.embedding_dim))
        else:
            self.register_parameter("register_tokens", None)

    def reset_parameters(self) -> None:
        """Initialize this module's own parameters.

        `mask_embedding` and `register_tokens` are owned directly by `MergeDNA`. Both are
        filled with truncated normal `N(0, 0.02)` to match the GPT-2 / BERT / LLaMA standard
        the rest of `init_weights` applies to all `nn.Linear`/`nn.Embedding` modules in the tree
        (including `self.embedder`).
        """
        torch.nn.init.trunc_normal_(self.mask_embedding, mean=0.0, std=0.02, a=-0.04, b=0.04)
        if self.register_tokens is not None:
            torch.nn.init.trunc_normal_(self.register_tokens, mean=0.0, std=0.02, a=-0.04, b=0.04)

    def _prepend_registers(self, z: torch.Tensor) -> torch.Tensor:
        """Prepend the learnable register tokens along the sequence axis. No-op when disabled.

        `z`: `(*B, S, D)` → `(*B, num_register_tokens + S, D)`. Registers carry no positional
        encoding (they're position-agnostic by design) and are broadcast across all batch dims.
        """
        if self.register_tokens is None:
            return z
        *B, _, _ = z.shape
        registers = self.register_tokens.to(z.dtype).expand(*B, -1, -1)  # (*B, R, D)
        return torch.cat([registers, z], dim=-2)

    def _strip_registers(self, z: torch.Tensor) -> torch.Tensor:
        """Strip the register prefix from the sequence axis. No-op when disabled."""
        if self.num_register_tokens == 0:
            return z
        return z[..., self.num_register_tokens :, :]

    def _prepend_register_counts(self, counts: torch.Tensor) -> torch.Tensor:
        """Prepend per-register count entries (= 1) to a `(*B, S)` counts vector. No-op when disabled.

        Registers don't represent any original base — but `log(0)` would mask them out of
        proportional attention entirely, so we treat them as singleton tokens (count = 1, log = 0,
        attention bias is a no-op). Output: `(*B, num_register_tokens + S)`.
        """
        if self.num_register_tokens == 0:
            return counts
        *B, _ = counts.shape
        prefix = counts.new_ones(*B, self.num_register_tokens)
        return torch.cat([prefix, counts], dim=-1)

    def _embed(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, N) int; mask: (B, N) bool with True = masked.
        z = self.embedder(x)  # (B, N, D)
        if mask is not None:
            # Replace masked positions with the learnable [MASK] embedding so the encoder gets a
            # consistent, learnable signal at masked positions instead of a zero vector. PE is
            # added afterwards so positional information is preserved.
            z = torch.where(mask.unsqueeze(-1), self.mask_embedding.to(z.dtype), z)
        z = z + self.pos_emb(z)
        return z

    def _encode(
        self,
        z: torch.Tensor,
        *,
        r_schedule: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor]:
        """Encode `z` through the local + latent encoders (no global merging in the latent step).

        Returns `(z, local_sms, latent_sms, counts)` where `counts` is the cumulative per-token
        size at the latent encoder's output — needed to chain into the decoder so proportional
        attention stays calibrated past module boundaries. The local encoder always merges; the
        latent encoder runs without merging here (its global ToMe step is invoked separately by
        `latent_mtr_pass` for the AMTM pre-training device).

        Register tokens (when enabled) are prepended between the local and latent encoders, so
        the latent encoder's input has shape `(*B, num_register_tokens + L, D)`. They never
        reach the local encoder — keeps the differentiable tokenizer's window/merge logic
        unchanged. The returned `counts` includes register entries (= 1) at the head.

        `r_schedule`: when `None` (default), sample a per-layer reduction schedule per the
        MergeDNA paper's Gaussian-on-N/2 rule. Callers that want to share one sampled schedule
        across multiple forward passes (e.g. `compute_loss` reusing the same `r_schedule` for
        the MTR and AMTM passes to amortize the `.item()` host-device sync) can pass an explicit
        list of length `num_local_layers`.
        """
        if r_schedule is None:
            n = z.size(-2)
            target_l = sampling.sample_compression_target_l(n, align=self.r_align, device=z.device)
            num_local_layers = len(getattr(self.local_encoder, "layers", []))
            r_schedule = sampling.uniform_r_schedule(n, target_l, num_layers=num_local_layers, align=self.r_align)
        z, local_sms, counts = self.local_encoder(z, merge_tokens=True, r_schedule=r_schedule)  # (*B, L, D)
        z = self._prepend_registers(z)  # (*B, R + L, D)
        counts = self._prepend_register_counts(counts)  # (*B, R + L)
        z, latent_sms, counts = self.latent_encoder(z, counts=counts, merge_tokens=False)
        return z, local_sms, latent_sms, counts

    def _decode(
        self,
        z: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
    ) -> torch.Tensor:
        # z: (*B, R + K, D) or (*B, R + L, D) — registers (when enabled) in front.
        # Local source matrix is data-only (registers are added after the local encoder); the
        # latent source matrix carries the register prefix as identity (extended block-diagonally
        # by `TransformerEncoderLayer` via `num_protected_prefix`).
        # Per the paper's skeleton (MergeDNA https://arxiv.org/pdf/2511.14806 §3): each decoder
        # block unmerges *first* (Ẑ_N = Sᵀ Ẑ_L), then runs its layers at the unmerged length.
        # `TransformerDecoder.forward` handles the unmerge internally; here we compute the
        # post-unmerge counts so proportional attention is calibrated at the right length.
        # All-None lists mean the corresponding encoder didn't merge; the decoder runs as a
        # plain transformer at fixed length.
        S_latent = merge_ops.compose(latent_sms) if latent_sms[0] is not None else None
        S_local = merge_ops.compose(local_sms) if local_sms[0] is not None else None
        counts_at_L = S_local.float().sum(dim=-1).to(z.dtype) if S_local is not None else None
        # Post-unmerge of the latent decoder is at length R+L. Each L-position represents
        # `counts_at_L[l]` original N-positions (carrying through the local-encoder merge);
        # registers contribute count=1 each → log(1)=0 leaves their attention bias unbiased.
        counts_at_L_full = self._prepend_register_counts(counts_at_L) if counts_at_L is not None else None
        z = self.latent_decoder(z, source_matrix=S_latent, counts=counts_at_L_full)  # (*B, R + L, D)
        z = self._strip_registers(z)  # (*B, L, D)
        # Post-unmerge of the local decoder is at base resolution N. Each N-position is a
        # duplicate of its parent L-token but conceptually a singleton at base — pass
        # `counts=None` so the layers run with no proportional-attention bias (every position
        # weighted equally, which matches "the local decoder reconstructs base-level details").
        z = self.local_decoder(z, source_matrix=S_local, counts=None)  # (*B, N, D)
        # Default `head=None` ties to the embedder weight (no extra params, no submodule
        # registration). User-supplied head is a Module and gets called normally.
        if self.head is None:
            # Tied output: F.linear is the canonical form (avoids an explicit transpose op,
            # pattern-matches Inductor / cuBLAS templates for fused matmul under torch.compile).
            return F.linear(z, self.embedder.weight)  # (*B, N, V)
        return self.head(z)  # (*B, N, V)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        r_schedule: list[int] | None = None,
    ) -> torch.Tensor:
        # x: (B, N) int -> logits: (B, N, V). The full inference pipeline: embed (with optional
        # AMTM mask substitution), local + latent encoders, latent + local decoders, head.
        # `r_schedule` is forwarded to `_encode`; see `_encode` and `compute_loss` for why.
        z = self._embed(x, mask)
        z, local_sms, latent_sms, _ = self._encode(z, r_schedule=r_schedule)
        return self._decode(z, local_sms, latent_sms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference API: embed + run local + latent encoders → `(z'_L, S_local)`.

        `z'_L` is the latent encoder's output at length L. `S_local` is the cumulative source
        matrix mapping L back to the original N positions. Use this for downstream tasks
        (fine-tuning, classification, embedding extraction).
        """
        z = self._embed(x)
        z_L_post_latent, local_sms, _latent_sms, _counts = self._encode(z)
        return z_L_post_latent, merge_ops.compose(local_sms)

    def mtr_pass(
        self,
        z_embedded: torch.Tensor,
        *,
        r_schedule: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None], torch.Tensor]:
        """Pass 1 of pre-training: local merging on, latent merging off.

        Returns `(logits, z_after_local, local_sms, counts_at_L)`. `logits` are the
        reconstruction predictions over all N positions; downstream pass 2 / 3 reuse the
        post-local-encoder state without re-running E_φ. The CE loss against the targets is
        computed by the caller (see `MergeDNALoss`).

        When register tokens are enabled, `z_after_local` and `counts_at_L` already include
        the prepended register prefix — `latent_mtr_pass` consumes them as-is and threads
        `num_protected_prefix=num_register_tokens` to the latent encoder so the registers stay
        identity-mapped through the AMTM merge.

        `r_schedule`: when `None` (default), sample a per-layer reduction schedule per the
        MergeDNA paper's Gaussian-on-N/2 rule. Pass an explicit schedule to share one sample
        across multiple passes — this halves the `.item()` host-device sync per training step
        when an outer caller drives the MTR + AMTM passes from the same schedule.
        """
        if r_schedule is None:
            n = z_embedded.size(-2)
            num_local_layers = len(getattr(self.local_encoder, "layers", []))
            target_l = sampling.sample_compression_target_l(n, align=self.r_align, device=z_embedded.device)
            r_schedule = sampling.uniform_r_schedule(n, target_l, num_layers=num_local_layers, align=self.r_align)
        z_after_local, local_sms, counts_at_L = self.local_encoder(
            z_embedded, merge_tokens=True, r_schedule=r_schedule
        )  # (*B, L, D)
        z_after_local = self._prepend_registers(z_after_local)  # (*B, R + L, D)
        counts_at_L = self._prepend_register_counts(counts_at_L)  # (*B, R + L)
        z_after_latent, latent_sms, _ = self.latent_encoder(z_after_local, counts=counts_at_L, merge_tokens=False)
        logits = self._decode(z_after_latent, local_sms, latent_sms)
        return logits, z_after_local, local_sms, counts_at_L

    def latent_mtr_pass(
        self,
        z_after_local: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        counts_at_L: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        r"""Pass 2: L'_MTR with latent merging on; trains θ\{φ}.

        Caller is responsible for `.detach()`-ing `z_after_local`, `local_sms`, and `counts_at_L`
        before passing them in (this enforces the θ\{φ} contract explicitly). Returns
        `(logits, latent_sms)`; the caller computes CE against the targets and uses
        `latent_sms` for downstream AMTM mask sampling.

        When register tokens are enabled, `z_after_local` already carries the register prefix
        (prepended by `mtr_pass`); we thread `num_protected_prefix=num_register_tokens` to the
        latent encoder so each merging layer's source matrix is block-diagonal with an identity
        prefix — registers pass through every merge step untouched.
        """
        z_K, latent_sms, _ = self.latent_encoder(
            z_after_local,
            counts=counts_at_L,
            merge_tokens=True,
            num_protected_prefix=self.num_register_tokens,
        )
        logits = self._decode(z_K, local_sms, latent_sms)
        return logits, latent_sms

    def amtm_pass(
        self,
        x: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
        *,
        mask_ratio: float = 0.15,
        r_schedule: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run pass 3: build the AMTM mask, run a masked forward, return logits + mask.

        Builds the 1/g-weighted mask from pass-2 source matrices and re-runs the pipeline on the
        masked input. The masked forward goes through the same content pipeline as passes 1-2
        (MergeDNA https://arxiv.org/pdf/2511.14806 §3.3 — only the AMTM-specific global ToMe in
        E_ψ is disabled, which `_encode` already does by default). Returns `(logits, mask_n)`
        where `logits` are over all N positions and `mask_n` is the `(B, N)` bool mask the
        caller restricts CE to.

        `r_schedule` is forwarded to `forward → _encode`; pass an explicit schedule to share one
        sample with the MTR pass and amortize the `.item()` host-device sync per training step.
        """
        n = x.size(-1)
        k = max(1, round(mask_ratio * n))
        mask_n = self._sample_amtm_mask(local_sms, latent_sms, k=k)  # (B, N) bool
        logits = self.forward(x, mask=mask_n, r_schedule=r_schedule)
        return logits, mask_n

    def _sample_amtm_mask(
        self,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
        *,
        k: int | None = None,
    ) -> torch.Tensor:
        """Build the AMTM base-level mask M_N from pass-2 source matrices using the 1/group-size rule.

        Pass-2 always merges, so both lists must be all-non-None; `merge.compose` raises
        otherwise. `k` controls how many L-tokens are masked per sequence; when `None`,
        defaults to `S_latent.size(-2)` (the original paper-spec coupling to latent depth).

        When register tokens are enabled, the latent source matrix is `(B, R + K, R + L)`
        block-diagonal (identity on the register prefix); we slice to the data-only block
        `(B, K, L)` here so register positions never contribute to the AMTM weights and the
        returned mask is `(B, N)` (data positions only) — matching what `MergeDNALoss` expects.
        """
        S_local = merge_ops.compose(local_sms)  # (B, L, N) bool — data only
        S_latent = merge_ops.compose(latent_sms)  # (B, R + K, R + L) bool when registers enabled
        if self.num_register_tokens > 0:
            S_latent = S_latent[..., self.num_register_tokens :, self.num_register_tokens :]  # (B, K, L)
        L = S_local.size(-2)

        # g_i = number of L-tokens that merged into latent token i; clamp to avoid /0.
        g = S_latent.sum(dim=-1).clamp_min(1).float()  # (B, K)
        l_to_k = S_latent.int().argmax(dim=-2)  # (B, L)
        weights = (1.0 / g).gather(dim=-1, index=l_to_k)  # (B, L); per-L-token mask prob ∝ 1/g

        num_samples = k if k is not None else S_latent.size(-2)
        num_samples = max(1, min(L, num_samples))  # local clamp; sampling.sample_amtm_mask raises otherwise.
        mask_l = sampling.sample_amtm_mask(weights, k=num_samples)  # (B, L) bool
        # Lift M_L to base level: each base inherits the mask flag of its L-token.
        return merge_ops.project_mask(mask_l, S_local)  # (B, N)  # (B, N)  # (B, N)  # (B, N)
