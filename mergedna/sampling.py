"""Stochastic samplers used by the MergeDNA pre-training loop.

Pure functions, pure inputs — no model state. Lifted out of `MergeDNA` so each can be unit-tested
in isolation (Monte Carlo / chi-square distribution checks) and reused across the three passes.

- `sample_compression_target_l`: variable-rate L target per MergeDNA
  (https://arxiv.org/pdf/2511.14806 §3.2 "Variable-rate compression"); Gaussian centred at N/2,
  clipped to [0.4N, 0.6N].
- `uniform_r_schedule`: split `N − target_L` across local-encoder layers; carry overflow forward
  when a layer's clamp would otherwise truncate the global target.
- `sample_amtm_mask`: 1/g-weighted multinomial without replacement (MergeDNA
  https://arxiv.org/pdf/2511.14806 §3.3 "Adaptive Masked Token Modeling"); raises on
  out-of-range `k`.
"""

import torch


def sample_compression_target_l(n: int, *, sigma_frac: float = 0.05, device: torch.device | None = None) -> int:
    """Sample a target post-local-encoder length L from `Normal(n/2, sigma_frac·n)`.

    Result is clipped to `[round(0.4·n), round(0.6·n)]` and rounded to int. With the default
    `sigma_frac = 0.05`, ~95% of mass already falls inside the clip range, so the clip mostly
    serves as a safety bound for the tails.
    """
    mean = n / 2.0
    std = sigma_frac * n
    sample = float(torch.normal(mean=mean, std=std, size=(), device=device).item())
    return int(round(max(0.4 * n, min(0.6 * n, sample))))


def uniform_r_schedule(n: int, target_l: int, *, num_layers: int) -> list[int]:
    """Distribute `n − target_l` reductions across `num_layers` with overflow carry-forward.

    The MergeDNA paper (https://arxiv.org/pdf/2511.14806 §3.2) pins overall `N → N/2` but
    doesn't specify the
    per-layer schedule. Default to uniform: `r_l = (n − target_l) / num_layers`. If a layer's
    intended `r_l` would consume more than the surviving sequence allows, clamp it to
    `current_seq_len − 1` (always leave at least one token) and **carry the surplus to the next
    layer**. The cumulative L hits `target_l` exactly when the budget fits, and degrades
    gracefully (closest reachable L) when it doesn't.
    """
    if num_layers <= 0:
        raise ValueError(f"{num_layers=} must be ≥ 1")
    total_r = max(0, n - target_l)
    base = total_r // num_layers
    rem = total_r - base * num_layers  # 0 ≤ rem < num_layers
    schedule: list[int] = []
    current_seq_len = n
    carry = rem  # extra reductions piled on the first layer; will roll forward if it doesn't fit.
    for _ in range(num_layers):
        wanted = base + carry
        max_allowed = max(0, current_seq_len - 1)  # always leave ≥ 1 token
        actual = min(wanted, max_allowed)
        schedule.append(actual)
        carry = wanted - actual  # surplus rolls into the next layer
        current_seq_len -= actual
    return schedule


def sample_amtm_mask(weights: torch.Tensor, k: int) -> torch.Tensor:
    """Sample exactly `k` positions per batch row without replacement, `P(j) ∝ weights[j]`.

    `weights` is `(*B, L)` non-negative; returns a `(*B, L)` bool tensor with exactly `k` Trues
    per row. Raises `ValueError` on `k < 0` or `k > L` — the caller passes a bad budget rather
    than relying on silent clamping (mirrors MergeDNA https://arxiv.org/pdf/2511.14806 §3.3
    which spells out
    `K` as a deliberate hyperparameter).
    """
    *B, L = weights.shape
    if k < 0:
        raise ValueError(f"k={k} must be ≥ 0")
    if k > L:
        raise ValueError(f"k={k} > L={L}")
    if k == 0:
        return torch.zeros(*B, L, dtype=torch.bool, device=weights.device)
    sampled = torch.multinomial(weights, num_samples=k, replacement=False)  # (*B, k)
    mask = torch.zeros(*B, L, dtype=torch.bool, device=weights.device)
    mask.scatter_(dim=-1, index=sampled, value=True)
    return mask
