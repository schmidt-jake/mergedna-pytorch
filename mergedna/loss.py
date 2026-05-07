"""Pre-training loss for MergeDNA: L_MTR + λ · L'_MTR + L_AMTM (paper §3.3, λ=0.25).

The model owns the architecture and returns predictions; this module owns the targets, the
cross-entropy reductions, and the λ weighting. Keeping them separate matches the standard
PyTorch `model + criterion` split and lets the model be reused for inference / fine-tuning
without dragging the pre-training objective along.
"""

import torch
import torch.nn.functional as F

from mergedna import sampling
from mergedna.model import MergeDNA


class MergeDNALoss(torch.nn.Module):
    r"""Combine the three MergeDNA pre-training passes into a single scalar loss.

    Wraps a `MergeDNA` and orchestrates passes 1 (L_MTR) + 2 (L'_MTR) + 3 (L_AMTM) against a CE
    objective on the original token ids. Pass 2 reuses pass-1's post-local-encoder outputs
    (detached) so passes 1 and 2 see the *same* segmentation while staying on the θ\{φ}
    contract from MergeDNA https://arxiv.org/pdf/2511.14806 §3.3. A single `r_schedule` is
    sampled at the top of `forward` and shared with the AMTM pass, which halves the
    `.item()` host-device sync per training step.

    Usage:
        criterion = MergeDNALoss(model)
        loss = criterion(x)
        loss.backward()
    """

    def __init__(
        self,
        model: MergeDNA,
        *,
        lambda_latent: float = 0.25,
        mask_ratio: float = 0.15,
    ) -> None:
        super().__init__()
        self.model = model
        self.lambda_latent = lambda_latent
        self.mask_ratio = mask_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        targets = x.long()  # F.cross_entropy rejects int32.

        # Shared prelude: embed once + sample one r_schedule for passes 1 & 3.
        z_embedded = self.model._embed(x)
        n = z_embedded.size(-2)
        num_local_layers = len(getattr(self.model.local_encoder, "layers", []))
        target_l = sampling.sample_compression_target_l(
            n, align=self.model.r_align, device=z_embedded.device
        )
        r_schedule = sampling.uniform_r_schedule(
            n, target_l, num_layers=num_local_layers, align=self.model.r_align
        )

        # Pass 1: L_MTR. Trains the full network including φ (the local merger).
        logits_p1, z_after_local, local_sms, counts_at_L = self.model.mtr_pass(
            z_embedded, r_schedule=r_schedule
        )
        # logits_p1: (B, N, V); F.cross_entropy expects (B, V, N) for the (B, N) targets layout.
        loss_mtr = F.cross_entropy(logits_p1.mT, targets)

        # Pass 2: L'_MTR — detach pass-1 outputs to enforce θ\{φ} (gradient does not flow back
        # into the local encoder / merger via this term).
        local_sms_det: list[torch.Tensor | None] = [
            s.detach() if s is not None else None for s in local_sms
        ]
        logits_p2, latent_sms = self.model.latent_mtr_pass(
            z_after_local.detach(), local_sms_det, counts_at_L.detach()
        )
        loss_mtr_prime = F.cross_entropy(logits_p2.mT, targets)

        # Pass 3: L_AMTM. Reuses passes 1+2's source matrices to weight the mask.
        logits_p3, mask_n = self.model.amtm_pass(
            x, local_sms_det, latent_sms, mask_ratio=self.mask_ratio, r_schedule=r_schedule
        )
        # CE on masked positions only; (B, N, V)[mask_n] → (M, V), targets[mask_n] → (M,).
        loss_amtm = F.cross_entropy(logits_p3[mask_n], targets[mask_n])

        return loss_mtr + self.lambda_latent * loss_mtr_prime + loss_amtm
