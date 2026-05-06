"""The full MergeDNA model: local encoder -> latent encoder -> latent decoder -> local decoder."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F


class MergeDNA(torch.nn.Module):
    def __init__(
        self,
        embedder: torch.nn.Embedding,
        local_encoder: torch.nn.Module,
        latent_encoder: torch.nn.Module,
        latent_decoder: torch.nn.Module,
        local_decoder: torch.nn.Module,
        *,
        pe_mode: str = "pre",
        tied_embeddings: bool = True,
    ):
        """Initialize the MergeDNA hierarchical autoencoder.

        `pe_mode` (gap G1): "pre" (default) adds sinusoidal PE once at the input;
        "post" is reserved for re-adding PE after each module boundary using cumulative S
        (not yet implemented — see plan-solutions-for-a-g-sleepy-babbage).

        `tied_embeddings` (gap G2): when True (default), output logits are
        `z @ embedder.weight.T`. When False, a separate `output_proj: Linear(D, V)` is learned.
        """
        super().__init__()
        if pe_mode not in ("pre", "post"):
            raise ValueError(f"pe_mode must be 'pre' or 'post', got {pe_mode!r}")
        if pe_mode == "post":
            raise NotImplementedError("pe_mode='post' is not yet implemented")
        self.pe_mode = pe_mode
        self.tied_embeddings = tied_embeddings
        self.embedder = embedder
        self.local_encoder = local_encoder
        self.latent_encoder = latent_encoder
        self.latent_decoder = latent_decoder
        self.local_decoder = local_decoder
        # Learnable [MASK] embedding for AMTM (gap C1). Kept separate from the base vocabulary
        # so the tied output projection (z @ embedder.weight.T) still emits A/C/G/T logits only.
        d_model = embedder.embedding_dim
        self.mask_embedding = torch.nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        if not tied_embeddings:
            self.output_proj = torch.nn.Linear(d_model, embedder.num_embeddings)

    def _embed(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, N) int; mask: (B, N) bool with True = masked.
        z = self.embedder(x)  # (B, N, D)
        if mask is not None:
            # Replace masked positions with the learnable [MASK] embedding so the encoder gets a
            # consistent, learnable signal at masked positions instead of a zero vector. PE is
            # added afterwards so positional information is preserved (gap C1).
            z = torch.where(mask.unsqueeze(-1), self.mask_embedding.to(z.dtype), z)
        z = z + self._sinusoidal_pe(z.size(-2), z.size(-1), device=z.device, dtype=z.dtype)
        return z

    @staticmethod
    def _sinusoidal_pe(seq_len: int, d_model: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Standard Vaswani-style sinusoidal positional encoding (N, D)."""
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(-1)  # (N, 1)
        i_half = torch.arange(d_model // 2, device=device, dtype=dtype)  # (D/2,)
        inv_freq = 10_000.0 ** (-2.0 * i_half / d_model)  # (D/2,)
        angles = pos * inv_freq  # (N, D/2)
        pe = torch.empty(seq_len, d_model, device=device, dtype=dtype)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        return pe

    def _encode(
        self, z: torch.Tensor, *, local_merge: bool, latent_merge: bool
    ) -> tuple[torch.Tensor, list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor]:
        """Encode `z`, threading proportional-attention `counts` from local to latent encoder.

        Returns `(z, local_sms, latent_sms, counts)` where `counts` is the cumulative per-token
        size at the latent encoder's output — needed to chain into the decoder so proportional
        attention stays calibrated past module boundaries (gap B1).
        """
        # Sample a target post-local-encoder length L per the paper's Gaussian-on-N/2 rule
        # (gap D1) and split into a uniform per-layer schedule (gap D2). Only applied when
        # local merging is on; the latent encoder still uses its merger's default policy.
        n = z.size(-2)
        r_schedule: list[int] | None = None
        if local_merge:
            target_l = self._sample_target_l(n, device=z.device)
            num_local_layers = len(getattr(self.local_encoder, "layers", []))
            r_schedule = self._uniform_r_schedule(n, target_l, num_layers=num_local_layers)
        # z: (B, N, D) -> (B, K, D) with K <= L <= N depending on the merge flags.
        z, local_sms, counts = self.local_encoder(z, merge_tokens=local_merge, r_schedule=r_schedule)
        z, latent_sms, counts = self.latent_encoder(z, counts=counts, merge_tokens=latent_merge)
        return z, local_sms, latent_sms, counts

    def _decode(
        self,
        z: torch.Tensor,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
    ) -> torch.Tensor:
        # z: (B, K, D) -> (B, L, D) -> (B, N, D) -> (B, N, V) via tied weights or separate Linear.
        # Compose per-layer source matrices into a single cumulative S for each module so the
        # decoders can run at fixed length and unmerge once at their boundary, mirroring the
        # paper's `Ẑ_N = Sᵀ Ẑ_L` formulation (papers/MergeDNA_notes.md:75). All-None lists mean
        # the corresponding encoder didn't merge; the decoder runs as a plain transformer.
        S_latent = self._compose_source_matrices(latent_sms) if latent_sms[0] is not None else None
        S_local = self._compose_source_matrices(local_sms) if local_sms[0] is not None else None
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
        # Tied (G2 default) reuses the embedder weight; untied uses a learned linear projection.
        if self.tied_embeddings:
            return z @ self.embedder.weight.T  # (B, N, V)
        return self.output_proj(z)  # (B, N, V)  # (B, N, V)

    def forward(
        self,
        x: torch.Tensor,
        *,
        local_merge: bool = True,
        latent_merge: bool = False,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, N) int -> logits: (B, N, V).
        z = self._embed(x, mask)
        z, local_sms, latent_sms, _ = self._encode(z, local_merge=local_merge, latent_merge=latent_merge)
        return self._decode(z, local_sms, latent_sms)

    def compute_loss(
        self,
        x: torch.Tensor,
        *,
        lambda_latent: float = 0.25,
        mask_ratio: float = 0.15,
    ) -> torch.Tensor:
        """Total pre-training loss: L_MTR + λ · L'_MTR + L_AMTM (paper eq. with λ=0.25).

        `mask_ratio` controls the AMTM masking budget (gap C3): we mask
        `K = max(1, round(mask_ratio * N))` base positions per sequence, weighted by the
        1/group-size rule from `papers/MergeDNA_notes.md:175-186`. Decoupling K from the latent
        merge depth means the mask budget is no longer ~N/8 with two halving latent layers; it's
        a free hyperparameter sitting at the standard MLM value.
        """
        targets = x.long()  # F.cross_entropy rejects int32
        N = x.size(-1)

        # Pass 1: L_MTR — local merging only; full reconstruction CE.
        z = self._embed(x)
        z_l, local_sms_p1, latent_sms_p1, _ = self._encode(z, local_merge=True, latent_merge=False)
        logits_p1 = self._decode(z_l, local_sms_p1, latent_sms_p1)  # (B, N, V)
        L_mtr = F.cross_entropy(logits_p1.transpose(1, 2), targets)

        # Pass 2: L'_MTR — latent merging too; φ frozen (no_grad through embedder + local encoder).
        # Sample the same kind of global L target (gap D1/D2) directly here since pass 2 doesn't
        # route through `_encode` (it needs to split no_grad/grad across the two encoders).
        with torch.no_grad():
            z_p2 = self._embed(x)
            num_local_layers = len(getattr(self.local_encoder, "layers", []))
            r_schedule_p2 = self._uniform_r_schedule(
                N, self._sample_target_l(N, device=z_p2.device), num_layers=num_local_layers
            )
            z_l_p2, local_sms_p2, counts_l_p2 = self.local_encoder(z_p2, merge_tokens=True, r_schedule=r_schedule_p2)
        z_k_p2, latent_sms_p2, _ = self.latent_encoder(z_l_p2, counts=counts_l_p2, merge_tokens=True)
        logits_p2 = self._decode(z_k_p2, local_sms_p2, latent_sms_p2)
        L_mtr_prime = F.cross_entropy(logits_p2.transpose(1, 2), targets)

        # Pass 3: L_AMTM — adaptive masked, no merging anywhere; CE only on masked positions.
        k = max(1, round(mask_ratio * N))
        mask_n = self._sample_amtm_mask(local_sms_p2, latent_sms_p2, k=k)  # (B, N) bool
        logits_p3 = self.forward(x, local_merge=False, latent_merge=False, mask=mask_n)
        L_amtm = F.cross_entropy(logits_p3[mask_n], targets[mask_n])

        return L_mtr + lambda_latent * L_mtr_prime + L_amtm

    def _sample_amtm_mask(
        self,
        local_sms: Sequence[torch.Tensor | None],
        latent_sms: Sequence[torch.Tensor | None],
        *,
        k: int | None = None,
    ) -> torch.Tensor:
        """Build the AMTM base-level mask M_N from pass-2 source matrices using the 1/group-size rule.

        Pass-2 always merges, so both lists must be all-non-None; `_compose_source_matrices` raises
        otherwise. `k` controls how many L-tokens are masked per sequence (gap C3); when `None`,
        defaults to `S_latent.size(-2)` (the original paper-spec coupling to latent depth).
        """
        S_local = self._compose_source_matrices(local_sms)  # (B, L, N) bool
        S_latent = self._compose_source_matrices(latent_sms)  # (B, K, L) bool
        B, L, _ = S_local.shape

        # g_i = number of L-tokens that merged into latent token i; clamp to avoid /0.
        g = S_latent.sum(dim=-1).clamp_min(1).float()  # (B, K)
        l_to_k = S_latent.int().argmax(dim=-2)  # (B, L)
        weights = (1.0 / g).gather(dim=-1, index=l_to_k)  # (B, L); per-L-token mask probability ∝ 1/g

        # Sample `k` L-token indices per batch row, weighted by 1/g, without replacement. Falls
        # back to S_latent.size(-2) when caller doesn't provide k (paper-spec default).
        num_samples = k if k is not None else S_latent.size(-2)
        num_samples = max(1, min(L, num_samples))
        sampled = torch.multinomial(weights, num_samples=num_samples, replacement=False)  # (B, k)
        mask_l = torch.zeros(B, L, dtype=torch.bool, device=S_local.device)
        mask_l.scatter_(dim=-1, index=sampled, value=True)  # (B, L)

        # Lift M_L to base level: each base inherits the mask flag of its L-token.
        n_to_l = S_local.int().argmax(dim=-2)  # (B, N)
        return mask_l.gather(dim=-1, index=n_to_l)  # (B, N)  # (B, N)

    @staticmethod
    def _sample_target_l(n: int, *, device: torch.device | None = None) -> int:
        """Sample a target post-local-encoder length L from Normal(n/2, 0.05·n), clipped to [0.4n, 0.6n].

        Matches the paper's variable-rate compression sampler (papers/MergeDNA_notes.md:39, 158).
        Replaces the per-layer `r_dist.sample()` path so the cumulative compression has a global
        target instead of being a product of independent layer-wise samples.
        """
        sample = float(torch.normal(mean=n / 2.0, std=0.05 * n, size=(), device=device).item())
        return int(round(max(0.4 * n, min(0.6 * n, sample))))

    @staticmethod
    def _uniform_r_schedule(n: int, target_l: int, *, num_layers: int) -> list[int]:
        """Distribute `n − target_l` reductions across `num_layers` uniformly.

        Remainder lands on the first layer so cumulative L hits the target exactly. Caller is
        responsible for passing this to `TransformerEncoder.forward(r_schedule=...)`.
        """
        if num_layers <= 0:
            raise ValueError(f"{num_layers=} must be ≥ 1")
        total_r = max(0, n - target_l)
        per_layer = total_r // num_layers
        rem = total_r - per_layer * num_layers
        return [per_layer + rem] + [per_layer] * (num_layers - 1)

    @staticmethod
    def _compose_source_matrices(sms: Sequence[torch.Tensor | None]) -> torch.Tensor:
        """Compose layer-wise source matrices into one (..., S_out, S_in) bool matrix.

        Each S_l is bool with exactly one True per column (one-hot assignment), so the float matmul
        of stacked S_l matrices is exact and the final .bool() recovers a valid source matrix.
        Caller must ensure no element is None — `None` means the corresponding encoder layer
        skipped merging and there is no source matrix to compose.
        """
        first = sms[0]
        if first is None:
            raise ValueError("cannot compose source matrices: list contains None entries")
        out = first.float()
        for s in sms[1:]:
            if s is None:
                raise ValueError("cannot compose source matrices: list contains None entries")
            out = s.float() @ out
        return out.bool()
