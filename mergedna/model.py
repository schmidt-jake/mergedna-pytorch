"""The full MergeDNA model: local encoder -> latent encoder -> latent decoder -> local decoder."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from mergedna import sampling
from mergedna.nn import merge as merge_ops
from mergedna.nn.transformer import TiedEmbeddingHead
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
    ):
        """Initialize the MergeDNA hierarchical autoencoder.

        `pos_emb`: Module mapping `(*, S, D) → (S, D)` positional encoding. Defaults to
        `SinusoidalPE()` (standard Vaswani sinusoidal). Pluggable seam for RoPE / ALiBi /
        learned PE.

        `head`: Module mapping `(*, S, D) → (*, S, V)` output logits. Defaults to
        `TiedEmbeddingHead(embedder)` which reuses the embedder weight (`z @ embedder.weight.T`).
        Pass an explicit `nn.Linear(D, V)` to learn independent output parameters instead.

        `r_align`: rounds each local-encoder layer's reduction count down to a multiple of this
        value. Defaults to 1 (no alignment). Set to the local encoder's window size when its
        attention is block-local — `BlockLocalSelfAttention` requires `S % window_size == 0`.

        After construction, call `mergedna.utils.init_weights(model)` to apply transformer-
        pretraining-standard init (truncated normal `N(0, 0.02)` on Linear/Embedding weights,
        zeros on Linear biases, ones on RMSNorm/LayerNorm scales) plus any module-specific
        overrides via `reset_parameters`. Without that call, parameters fall back to PyTorch's
        per-module defaults (Kaiming-uniform on Linear, `N(0, 1)` on Embedding) which are
        suboptimal for transformer pretraining.
        """
        super().__init__()
        self.embedder = embedder
        self.pos_emb = pos_emb if pos_emb is not None else SinusoidalPE()
        self.head = head if head is not None else TiedEmbeddingHead(embedder)
        self.local_encoder = local_encoder
        self.latent_encoder = latent_encoder
        self.latent_decoder = latent_decoder
        self.local_decoder = local_decoder
        self.r_align = r_align
        # Learnable [MASK] embedding for AMTM. Kept separate from the base vocabulary so the
        # default tied head emits A/C/G/T logits only. Allocated empty here; filled in
        # `reset_parameters`, which is invoked by `mergedna.utils.init_weights`.
        self.mask_embedding = torch.nn.Parameter(torch.empty(embedder.embedding_dim))

    def reset_parameters(self) -> None:
        """Initialize this module's own parameters.

        `mask_embedding` is owned directly by `MergeDNA`. It's filled with truncated normal
        `N(0, 0.02)` to match the GPT-2 / BERT / LLaMA standard `init_weights` applies to all
        `nn.Linear`/`nn.Embedding` modules in the tree (including `self.embedder`).
        """
        torch.nn.init.trunc_normal_(self.mask_embedding, mean=0.0, std=0.02, a=-0.04, b=0.04)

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
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor]:
        """Encode `z` through the local + latent encoders (no global merging in the latent step).

        Returns `(z, local_sms, latent_sms, counts)` where `counts` is the cumulative per-token
        size at the latent encoder's output — needed to chain into the decoder so proportional
        attention stays calibrated past module boundaries. The local encoder always merges; the
        latent encoder runs without merging here (its global ToMe step is invoked separately by
        `latent_mtr_pass` for the AMTM pre-training device).
        """
        # Sample a target post-local-encoder length L per the MergeDNA paper's Gaussian-on-N/2
        # rule (https://arxiv.org/pdf/2511.14806 §3.2) and split into a uniform per-layer schedule.
        n = z.size(-2)
        target_l = sampling.sample_compression_target_l(n, align=self.r_align, device=z.device)
        num_local_layers = len(getattr(self.local_encoder, "layers", []))
        r_schedule = sampling.uniform_r_schedule(n, target_l, num_layers=num_local_layers, align=self.r_align)
        z, local_sms, counts = self.local_encoder(z, merge_tokens=True, r_schedule=r_schedule)
        z, latent_sms, counts = self.latent_encoder(z, counts=counts, merge_tokens=False)
        return z, local_sms, latent_sms, counts

    def _decode(
        self,
        z: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
    ) -> torch.Tensor:
        # z: (B, K, D) -> (B, L, D) -> (B, N, D) -> (B, N, V) via the configured head.
        # Compose per-layer source matrices into a single cumulative S for each module so the
        # decoders can run at fixed length and unmerge once at their boundary, mirroring the
        # paper's `Ẑ_N = Sᵀ Ẑ_L` formulation (MergeDNA https://arxiv.org/pdf/2511.14806 §3).
        # All-None lists mean
        # the corresponding encoder didn't merge; the decoder runs as a plain transformer.
        S_latent = merge_ops.compose(latent_sms) if latent_sms[0] is not None else None
        S_local = merge_ops.compose(local_sms) if local_sms[0] is not None else None
        # counts at L = how many original N-positions each L-token represents.
        counts_at_L = S_local.float().sum(dim=-1).to(z.dtype) if S_local is not None else None
        # counts at K = cumulative back to N (B2): combine S_latent (K←L) with counts_at_L.
        if S_latent is not None and counts_at_L is not None:
            counts_at_K = (S_latent.float() @ counts_at_L.unsqueeze(-1)).squeeze(-1).to(z.dtype)
        elif S_latent is not None:
            counts_at_K = S_latent.float().sum(dim=-1).to(z.dtype)
        else:
            counts_at_K = None
        z = self.latent_decoder(z, source_matrix=S_latent, counts=counts_at_K)
        z = self.local_decoder(z, source_matrix=S_local, counts=counts_at_L)
        return self.head(z)  # (B, N, V)

    def forward(self, x: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, N) int -> logits: (B, N, V). The full inference pipeline: embed (with optional
        # AMTM mask substitution), local + latent encoders, latent + local decoders, head.
        z = self._embed(x, mask)
        z, local_sms, latent_sms, _ = self._encode(z)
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
        self, z_embedded: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None], torch.Tensor]:
        """Pass 1: L_MTR with local merging on, latent merging off. Trains all of φ, ψ, ω, ζ.

        Returns `(loss, z_after_local, local_sms, counts_at_L)` so pass 2 / 3 can reuse the
        post-local-encoder state without re-running E_φ.
        """
        n = z_embedded.size(-2)
        num_local_layers = len(getattr(self.local_encoder, "layers", []))
        target_l = sampling.sample_compression_target_l(n, align=self.r_align, device=z_embedded.device)
        r_schedule = sampling.uniform_r_schedule(n, target_l, num_layers=num_local_layers, align=self.r_align)
        z_after_local, local_sms, counts_at_L = self.local_encoder(z_embedded, merge_tokens=True, r_schedule=r_schedule)
        z_after_latent, latent_sms, _ = self.latent_encoder(z_after_local, counts=counts_at_L, merge_tokens=False)
        logits = self._decode(z_after_latent, local_sms, latent_sms)
        loss = F.cross_entropy(logits.transpose(1, 2), targets)
        return loss, z_after_local, local_sms, counts_at_L

    def latent_mtr_pass(
        self,
        z_after_local: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        counts_at_L: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        r"""Pass 2: L'_MTR with latent merging on; trains θ\{φ}.

        Caller is responsible for `.detach()`-ing `z_after_local`, `local_sms`, and `counts_at_L`
        before passing them in (this enforces the θ\{φ} contract explicitly). Returns
        `(loss, latent_sms)` for downstream AMTM mask sampling.
        """
        z_K, latent_sms, _ = self.latent_encoder(z_after_local, counts=counts_at_L, merge_tokens=True)
        logits = self._decode(z_K, local_sms, latent_sms)
        loss = F.cross_entropy(logits.transpose(1, 2), targets)
        return loss, latent_sms

    def amtm_pass(
        self,
        x: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
        *,
        mask_ratio: float = 0.15,
    ) -> torch.Tensor:
        """Run pass 3: L_AMTM.

        Builds the 1/g-weighted mask from pass-2 source matrices, re-runs the pipeline on the
        masked input, returns CE on masked positions only. The masked forward goes through the
        same content pipeline as passes 1-2 (MergeDNA https://arxiv.org/pdf/2511.14806 §3.3 —
        only the AMTM-specific global ToMe in E_ψ is disabled, which `_encode` already does by
        default).
        """
        targets = x.long()
        n = x.size(-1)
        k = max(1, round(mask_ratio * n))
        mask_n = self._sample_amtm_mask(local_sms, latent_sms, k=k)  # (B, N) bool
        logits = self.forward(x, mask=mask_n)
        return F.cross_entropy(logits[mask_n], targets[mask_n])

    def compute_loss(
        self,
        x: torch.Tensor,
        *,
        lambda_latent: float = 0.25,
        mask_ratio: float = 0.15,
    ) -> torch.Tensor:
        r"""Total pre-training loss: L_MTR + λ · L'_MTR + L_AMTM (paper eq. with λ=0.25).

        Embeds the input **once** (shared prelude) and threads the embedded tensor through all
        three passes. Pass 2 reuses pass-1's post-local-encoder outputs (`z_after_local`,
        `local_sms`, `counts_at_L`) detached, instead of re-embedding and re-running E_φ — both
        cheaper and ensures pass 1 and pass 2 see the *same* segmentation
        (MergeDNA https://arxiv.org/pdf/2511.14806 §3.3 — pass 2 trains θ\{φ}).

        `mask_ratio` (default 0.15) controls the AMTM masking budget; we mask
        `K = max(1, round(mask_ratio * N))` base positions per sequence weighted by 1/g_i.
        """
        targets = x.long()  # F.cross_entropy rejects int32

        # Shared prelude: embed once.
        z_embedded = self._embed(x)

        # Pass 1: L_MTR.
        L_mtr, z_after_local, local_sms, counts_at_L = self.mtr_pass(z_embedded, targets)

        # Pass 2: L'_MTR — detach pass-1 outputs to enforce θ\{φ}.
        local_sms_det: list[torch.Tensor | None] = [s.detach() if s is not None else None for s in local_sms]
        L_mtr_prime, latent_sms = self.latent_mtr_pass(
            z_after_local.detach(), local_sms_det, counts_at_L.detach(), targets
        )

        # Pass 3: L_AMTM.
        L_amtm = self.amtm_pass(x, local_sms_det, latent_sms, mask_ratio=mask_ratio)

        return L_mtr + lambda_latent * L_mtr_prime + L_amtm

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
        """
        S_local = merge_ops.compose(local_sms)  # (B, L, N) bool
        S_latent = merge_ops.compose(latent_sms)  # (B, K, L) bool
        L = S_local.size(-2)

        # g_i = number of L-tokens that merged into latent token i; clamp to avoid /0.
        g = S_latent.sum(dim=-1).clamp_min(1).float()  # (B, K)
        l_to_k = S_latent.int().argmax(dim=-2)  # (B, L)
        weights = (1.0 / g).gather(dim=-1, index=l_to_k)  # (B, L); per-L-token mask prob ∝ 1/g

        num_samples = k if k is not None else S_latent.size(-2)
        num_samples = max(1, min(L, num_samples))  # local clamp; sampling.sample_amtm_mask raises otherwise.
        mask_l = sampling.sample_amtm_mask(weights, k=num_samples)  # (B, L) bool
        # Lift M_L to base level: each base inherits the mask flag of its L-token.
        return merge_ops.project_mask(mask_l, S_local)  # (B, N)  # (B, N)  # (B, N)
