# MergeDNA

A PyTorch implementation of [MergeDNA](https://arxiv.org/pdf/2511.14806), masked language model that learns to merge internal token representations for efficient processing.

## Getting started

1. `make init` installs the project dependencies
1. `make tests` runs the tests
1. `make test-data` downloads a small amount of real DNA data for running the E2E test
1. `uv run pytest tests -m slow -k test_overfit_batch` sanity-checks the model can at least memorize real DNA

## Design decisions

Not all design choices were spelled out in [MergeDNA](https://arxiv.org/pdf/2511.14806). This
repo makes intelligent guesses where the paper is underspecified, plus a few deliberate
departures where the paper text and its cited references diverge. The major ones:

| Aspect | Choice in this repo | Where |
|---|---|---|
| Local Encoder layer norm | Pre-LN (attention and MLP submodules normalize their own inputs) | `TransformerEncoderLayer` (`mergedna/nn/transformer.py`) |
| Position encoding | Sinusoidal (RoPE / ALiBi NYI) | `MergeDNA.__init__` (`mergedna/model.py`) |
| `[MASK]` substitution | Learnable `D`-vector outside the embedding table | `MergeDNA.mask_embedding` (`mergedna/model.py`) |
| Local-encoder merge primitive | Per-window Bipartite Soft Matching with alternating partition (A = even within-window indices, B = odd); a `LocalAllToAll` top-`r` variant exists as an alternative | `LocalBipartite`, `LocalAllToAll` (`mergedna/nn/merge.py`) |
| Soft-merge backend | Hard length-reducing forward + DTEM-style soft adjacency in the backward pass via straight-through estimation. Closer to MergeDNA prose ("tokens not selected for merging pass through unchanged") than to DTEM's true-soft mechanism (which keeps A-tokens alive at reduced size and so does not reduce length during training). See `soft_grouping`'s docstring for the `(prescale, tau)` reparameterization of DTEM's `(tau1, tau2)`. | `LocalSoftSTE`, `SoftBipartiteSTE`, `soft_grouping` (`mergedna/nn/soft_merge.py`) |
| Per-layer `r_l` schedule | Uniform across local-encoder layers with overflow carry-forward and window-divisibility align | `uniform_r_schedule` (`mergedna/sampling.py`) |
| Compression-target sampler | Gaussian centered at `N/2`, `σ = 0.05·N` (~95% mass already in `[0.4N, 0.6N]`); clipped to that range and aligned to the local encoder's window size | `sample_compression_target_l` (`mergedna/sampling.py`) |
| AMTM `P_L(j)` weighting | `∝ 1/g_i` (the typo-corrected reading of the paper's `∝ w_i / g_i = 1/g_i^2`). The paper's qualitative description satisfies both readings; `1/g_i` is the natural per-token weight and is what we ship. | `MergeDNA._sample_amtm_mask` (`mergedna/model.py`) |
| AMTM mask budget | `mask_ratio · N` (default `mask_ratio = 0.15`) — decoupled from the latent depth `K`. Paper-spec coupling to `K` is still available by calling `_sample_amtm_mask(k=None)` directly. | `MergeDNALoss.forward`, `MergeDNA._sample_amtm_mask` (`mergedna/loss.py`, `mergedna/model.py`) |
| `L_AMTM` normalization | Mean over `|M_N|` base-level masked positions (the math-natural mean), not the paper's literal `1/K` (which is not a mean over its summands when any masked latent token has `g_i > 1`) | `MergeDNALoss.forward` (`mergedna/loss.py`) |
| Tokenizer ordering | `A=0, C=1, G=2, T=3` (the paper writes `{A, T, C, G}`; both are arbitrary and internally consistent) | `Tokenizer.dna` (`mergedna/nn/tokenizer.py`) |
| Pass-2 (`θ\{φ}`) gradient isolation | Explicit `.detach()` on every pass-1 → pass-2 hand-off (the local-encoder output, the per-layer source matrices, and `counts_at_L`). Strictly stronger than the paper's "is not updated in this step" — the gradient cannot flow back into the local encoder via this loss term regardless of optimizer state. | `MergeDNALoss.forward` (`mergedna/loss.py`) |
| Three-pass forward sharing | Pass 2 reuses pass 1's local-encoder output (detached); only two distinct local-encoder forwards run per step across the three paper passes. | `MergeDNALoss.forward` (`mergedna/loss.py`) |
| Register tokens | Optional learnable register tokens prepended at the latent-encoder boundary; default `num_register_tokens = 0` (off, paper-default behavior). When enabled, the source matrix is extended block-diagonally with an identity prefix so registers pass every merge unchanged and never enter the AMTM weights. | `MergeDNA.__init__` / `MergeDNA._prepend_registers`, `merge.with_identity_prefix` |

## Extending ideas (NYI)

- RoPE/ALiBi support
- autoregressive modeling (next token prediction) option (for e.g. sequence generation)
- Context parallelism (probably overkill since the whole point of the architecture is to reduce context length)
- restrict merges to adjacent tokens?
