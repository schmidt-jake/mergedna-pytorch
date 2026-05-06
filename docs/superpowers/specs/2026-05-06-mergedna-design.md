# MergeDNA Implementation Design

**Date:** 2026-05-06
**Status:** Approved (ready for implementation plan)
**Scope:** Architecture + losses + overfit-a-batch test (no real dataset, no training loop, no evaluation)
**Reference:** `papers/MergeDNA.pdf`, `papers/MergeDNA_notes.md`, `papers/ToMe.pdf`, `papers/DTEM.pdf`

---

## 1. Goal

Build a production-quality PyTorch implementation of the MergeDNA architecture sufficient to:

1. Construct the full model end-to-end (Local Encoder → Latent Encoder → Latent Decoder → Local Decoder).
2. Compute the joint pre-training loss `L_total = L_MTR + 0.25 · L'_MTR + L_AMTM` via three forward passes per step.
3. Pass an overfit-a-batch test demonstrating gradients flow through the differentiable tokenizer (the Local Encoder).
4. Be unit-testable per-component for shape, numerical, autograd, and `torch.compile` correctness.

Out of scope: real RefSeq data loading, FASTA parsing, multi-GPU, evaluation suites, 100k-step convergence runs.

---

## 2. Design decisions (settled during brainstorm)

| Decision | Choice |
|---|---|
| Local-attention variant | **Block-local** (non-overlapping windows of size W). |
| Source matrix `S` representation | **Dense bool tensor** `(*B, L, N)`. |
| `MergeDNA.forward` API | Three named pass methods (`mtr_pass`, `latent_mtr_pass`, `amtm_pass`) plus `forward` that sums them. |
| Differentiable merge mechanism | **Soft assignment via score-weighted average** on grouping-embedding cosine scores; hard top-`r` at inference. |
| Source-matrix terminology | Standardised on "source matrix" everywhere (rename existing `merge_matrix` → `source_matrix`). |
| Position encoding | Sinusoidal added once at input embedding (`x = embed(x); x = x + pos_emb(positions)`); pluggable Module so RoPE / ALiBi can be swapped in later by also swapping the attention `Callable`. |
| Norm + MLP | Pre-norm `torch.nn.RMSNorm` + `nn.Sequential(RMSNorm, Linear, GeLU, Linear, Dropout)` MLP, defined inline at construction sites (no dedicated `mlp.py`/`norm.py`). |
| Grouping embedding | Single `nn.Linear(D, d')` with `d' = 64`, passed in via composition (no dedicated `grouping.py`). |
| Per-layer `r_l` schedule | Uniform: split `N − L_target` evenly across the four Local Encoder layers (with leftover carried forward on clamp). |

---

## 3. Module map

```
mergedna/
  model.py                ← MergeDNA (encode, mtr_pass, latent_mtr_pass, amtm_pass, forward, _run_pass{1,2,3})
  nn/
    attention.py          ← keep MultiHeadSelfAttention; + local_attention (Callable),
                            + proportional_attention (Callable; size-weighted SDPA, used by global stack)
    merge.py              ← finish Bipartite (block-local); + LocalToMeMerger; + GlobalToMeMerger;
                            rename "merge matrix" → "source matrix" throughout
    source_matrix.py      ← init_source_matrix, unmerge, project_mask, compose
    transformer.py        ← keep TransformerLayer; + ToMeLayer (threads (z, S); used for both local and global stacks via composition)
    tokenizer.py          ← extend vocab with <mask> (BASES + ['<mask>']); MASK_ID = 4, VOCAB_SIZE = 5
  losses.py               ← mtr_loss, masked_mtr_loss
  sampling.py             ← sample_compression_target_L, sample_amtm_mask
  utils.py                ← sinusoidal_position_table(max_len, D)

tests/
  conftest.py             ← shared fixtures: tiny_config, model, device, dtype_ctx
  test_e2e.py             ← realised overfit-a-batch (1k SGD steps on 4 examples, N=64)
  test_source_matrix.py   ← invariants, unmerge, project_mask, compose
  test_merge.py           ← Bipartite, LocalToMeMerger
  test_attention.py       ← local_attention, tome_global_attention
  test_transformer.py     ← LocalToMeLayer, Transformer stack
  test_sampling.py        ← both samplers, distribution checks
  test_losses.py          ← against torch.nn.functional reference
  test_model.py           ← MergeDNA per-pass + forward
  test_compile.py         ← per-component torch.compile, zero graph breaks
```

Inlined / not getting their own files (per composition style): MLP, RMSNorm, base embedding, head, grouping-embedding linear, positional-encoding Module — all constructed at call sites and passed in via `__init__`.

---

## 4. Component interfaces

Tensor-dim notation per `CLAUDE.md`: `*B` = one or more batch dims; `N` = unmerged length; `L` = merged length; `W` = window length; `D` = embedding dim.

### `nn/source_matrix.py`

```python
def init_source_matrix(*B: int, N: int, device, dtype=torch.bool) -> Tensor:
    """Identity. Returns S^(0): (*B, N, N) bool."""

def unmerge(z: Tensor, S: Tensor) -> Tensor:
    """Sᵀ · z. z: (*B, L, D), S: (*B, L, N) -> (*B, N, D).
    For bool masks: M_L (*B, L) + S (*B, L, N) -> M_N (*B, N) by viewing M as (*B, L, 1)."""

def project_mask(M_L: Tensor, S: Tensor) -> Tensor:
    """Bool-typed alias for unmerge: (*B, L), (*B, L, N) -> (*B, N)."""

def compose(S_outer: Tensor, S_inner: Tensor) -> Tensor:
    """For Pass 2: S_outer (*B, K, L) ∘ S_inner (*B, L, N) -> (*B, K, N) bool."""
```

### `nn/merge.py`

```python
class Bipartite:
    """Block-local bipartite soft matching within windows of size W.
    Returns the assignment, not a merged tensor — the caller applies the merge so
    grouping-embedding features and residual features stay decoupled."""
    def __call__(self, scores: Tensor) -> Tensor:
        # scores: (*B, num_windows, W//2, W//2) cosine sim (a-set vs b-set)
        # returns assignment: (*B, num_windows, W//2) int — for each a-token, the b-token to merge into; -1 = unmerged
        ...

class LocalToMeMerger(torch.nn.Module):
    """Composes: grouping_embedding → Bipartite (block-local) → apply merge to (z, S).
    The 'anchor' dimension of S is the original base count N."""
    def __init__(self, grouping_embedding: torch.nn.Module, bipartite: Bipartite, window: int):
        ...
    def forward(self, z: Tensor, S: Tensor, r: int) -> tuple[Tensor, Tensor]:
        # z: (*B, L_in, D), S: (*B, L_in, N), r: pairs to merge
        # returns z_out: (*B, L_in - r, D), S_out: (*B, L_in - r, N)

class GlobalToMeMerger(torch.nn.Module):
    """Composes: grouping_embedding → bipartite-soft-matching across the *whole sequence*
    (a/b chunked halves, no windowing) → apply merge to (z, S').
    Used inside latent_encoder_global; anchor dim of S is the latent encoder's input length L."""
    def __init__(self, grouping_embedding: torch.nn.Module):
        ...
    def forward(self, z: Tensor, S: Tensor, r: int) -> tuple[Tensor, Tensor]:
        # z: (*B, K_in, D), S: (*B, K_in, L), r: pairs to merge
        # returns z_out: (*B, K_in - r, D), S_out: (*B, K_in - r, L)
```

`merge()` (the existing top-level helper using `scatter_reduce`) keeps its signature; only its `merge_matrix` parameter is renamed to `source_matrix`.

### `nn/attention.py` (additions)

```python
def local_attention(q, k, v, *, window: int, key_padding_mask: Tensor | None = None) -> Tensor:
    """Block-local SDPA. q,k,v: (*B, H, S, E_h) where S % window == 0 (caller pads).
    Reshapes to (*B*num_windows, H, W, E_h), applies SDPA, reshapes back."""

def proportional_attention(q, k, v, *, sizes: Tensor) -> Tensor:
    """ToMe-style size-weighted SDPA: scores += log(sizes) before softmax.
    sizes: (*B, S) int (number of originals each current token represents).
    Output shape is unchanged: (*B, H, S, E_h). Token-count reduction is the merger's job, not this function's."""
```

`MultiHeadSelfAttention` is unchanged; both new functions plug into its `attention` Callable slot. The "global" stack reduction comes from `GlobalToMeMerger` running between attention and MLP in each layer, exactly mirroring the local stack — but operating across the whole sequence rather than within fixed windows.

### `nn/transformer.py`

Keep `TransformerLayer` and `Transformer` as-is. Add:

```python
class ToMeLayer(torch.nn.Module):
    """Same shape as TransformerLayer but threads the source matrix S.
    Composition: attention → merger → mlp. Used for both the local and global stacks
    via different attention/merger compositions:
      - local stack:  local_attention + LocalToMeMerger  (block-local)
      - global stack: proportional_attention + GlobalToMeMerger
    """
    def __init__(self, attention, merger, mlp, **attn_kwargs):
        ...
    def forward(self, z, S, r) -> tuple[Tensor, Tensor]:
        z = z + self.attention(z, **self._build_attn_kwargs(S))   # local: window=W; global: sizes=S.sum(-1)
        z, S = self.merger(z, S, r)                                # merger reduces tokens & updates S
        z = z + self.mlp(z)                                        # standard MLP
        return z, S
```

### `nn/tokenizer.py`

Extend vocab to `['A','T','C','G','<mask>']`; constants `BASES`, `MASK_ID = 4`, `VOCAB_SIZE = 5`.

### `losses.py`

```python
def mtr_loss(logits: Tensor, x: Tensor) -> Tensor:
    """Mean cross-entropy over all N positions. logits: (*B, N, V), x: (*B, N) int."""

def masked_mtr_loss(logits: Tensor, x: Tensor, mask: Tensor) -> Tensor:
    """Mean cross-entropy over masked positions only. mask: (*B, N) bool."""
```

### `sampling.py`

```python
def sample_compression_target_L(N: int, *, sigma_frac: float = 0.05) -> int:
    """Gaussian centred at N/2, std N*sigma_frac, clipped to [round(0.4N), round(0.6N)]."""

def sample_amtm_mask(weights: Tensor, k: int) -> Tensor:
    """Sample exactly k positions per batch row without replacement, P(j) ∝ weights[j].
    weights: (*B, L). Returns (*B, L) bool with exactly k True per row."""
```

### `model.py`

```python
class MergeDNA(torch.nn.Module):
    def __init__(
        self,
        embed: torch.nn.Module,                  # (*B, N) -> (*B, N, D)
        pos_emb: torch.nn.Module,                # positions (S,) -> (S, D)
        local_encoder: torch.nn.Module,          # forward(z, S, target_L) -> (z_L, S_L)
        latent_encoder: torch.nn.Module,         # standard transformer stack
        latent_encoder_global: torch.nn.Module,  # global-ToMe variant; forward -> (z_K, S')
        latent_decoder: torch.nn.Module,
        local_decoder: torch.nn.Module,
        head: torch.nn.Module,                   # (*B, N, D) -> (*B, N, V)
        latent_loss_weight: float = 0.25,
    ): ...

    def encode(self, x) -> tuple[Tensor, Tensor]:
        """Inference API: returns (z'_L, S)."""

    def mtr_pass(self, x) -> Tensor:                                  # L_MTR
    def latent_mtr_pass(self, z_L, S) -> tuple[Tensor, Tensor]:       # (L'_MTR, S')
    def amtm_pass(self, x, S, S_prime) -> Tensor:                     # L_AMTM
    def forward(self, x) -> Tensor: ...                               # L_total
```

---

## 5. Three-pass orchestration

Use a private `_run_pass1(x) → _Pass1Outputs(z_L, S, logits)` so `mtr_pass(x)` and `forward(x)` share a single encode without instance state. Same shape for `_run_pass2`, `_run_pass3`.

### Shared prelude

```python
h = embed(x)                                 # (*B, N, D)
h = h + pos_emb(arange(N))                   # (*B, N, D)
```

### Pass 1 — `_run_pass1` → `L_MTR`

```python
target_L = sample_compression_target_L(N)
schedule = split_evenly(N - target_L, num_local_layers=4)
z_L, S = local_encoder(h, schedule)           # (*B, L, D), (*B, L, N)
z_L_prime = latent_encoder(z_L)               # (*B, L, D)
z_L_hat   = latent_decoder(z_L_prime)         # (*B, L, D)
z_N_hat   = unmerge(z_L_hat, S)               # (*B, N, D)
x_hat     = local_decoder(z_N_hat)            # (*B, N, D)
logits    = head(x_hat)                       # (*B, N, V)
L_MTR     = mtr_loss(logits, x)
```

### Pass 2 — `_run_pass2(z_L.detach(), S.detach())` → `(L'_MTR, S')`

Trains ψ, ω, ζ only.

```python
z_K, S_prime = latent_encoder_global(z_L_det) # (*B, K, D), (*B, K, L)
z_K_hat = latent_decoder(z_K)                 # (*B, K, D)
z_L_hat = unmerge(z_K_hat, S_prime)           # (*B, L, D)
z_N_hat = unmerge(z_L_hat, S_det)             # (*B, N, D)
x_hat   = local_decoder(z_N_hat)
L_latent_MTR = mtr_loss(head(x_hat), x)
```

### Pass 3 — `_run_pass3(x, S.detach(), S_prime)` → `L_AMTM`

```python
# Step A: compute per-local-token mask weights w[j] = 1 / g_{owner(j)}
g          = S_prime.sum(dim=-1)              # (*B, K)         group sizes
owner_idx  = S_prime.long().argmax(dim=-2)    # (*B, L)         which K-token owns each L-token
w          = (1.0 / g).gather(dim=-1, index=owner_idx)  # (*B, L)
# Step B: sample mask in token space, project to base space, run standard pipeline on masked input
M_L  = sample_amtm_mask(w, k=K)               # (*B, L) bool, exactly K Trues per row
M_N  = project_mask(M_L, S_det)               # (*B, N) bool
x_m  = torch.where(M_N, MASK_ID, x)           # (*B, N) int
# Re-run the Pass-1 architecture (no global merging in E_ψ) on x_m, sampling a fresh target_L:
target_L_amtm = sample_compression_target_L(N)
schedule_amtm = split_evenly(N - target_L_amtm, num_local_layers=4)
... (same shape sequence as Pass 1) ...        # → logits_m: (*B, N, V)
L_AMTM = masked_mtr_loss(logits_m, x, M_N)
```

Note on `k`: the paper specifies the AMTM mask budget equals `K` (the number of latent-essential tokens) — not `L - K`. With the convention `K = L // 2`, that's `k = L // 2` masked local tokens.

### `forward`

```python
p1 = self._run_pass1(x)
L_lat, S_prime = self._run_pass2(p1.z_L.detach(), p1.S.detach())
L_amtm         = self._run_pass3(x, p1.S.detach(), S_prime)
return mtr_loss(p1.logits, x) + self.latent_loss_weight * L_lat + L_amtm
```

### Parameter sharing between `latent_encoder` and `latent_encoder_global`

Both stacks reuse the *same* `qkv_proj`, `out_proj`, and `mlp` Python objects via composition; only the `attention` Callable (and a thin layer wrapper to surface `S'`) differs. `model.parameters()` deduplicates by identity → optimizer / state-dict are unaffected.

### `K` (AMTM mask budget)

`K` falls out of `latent_encoder_global`'s reduction; default `K = L // 2` (the global ToMe halves the token count, mirroring the local ToMe halving N → N/2).

---

## 6. Edge cases, invariants, numerics

### Source-matrix invariants (every Local Encoder layer)

- `S.shape == (*B, L_current, N)`, `S.dtype == bool`.
- `S.sum(dim=-2) == 1` everywhere (every base owned by exactly one merged token).
- `S.sum(dim=-1) >= 1` everywhere (every merged token owns ≥ 1 base).
- Non-merged token rows preserved bit-for-bit across the layer.

### Block-local + variable `L` padding

After layer ℓ, `L_ℓ` is generally not a multiple of `W`. Right-pad with zero embeddings to `ceil(L_ℓ / W) * W` and carry a key-padding mask. Padding region:

- attention scores → `-inf` (mask in SDPA);
- grouping-embedding cosine scores → `-inf` (Bipartite never selects padding);
- source-matrix rows → all-zero (unmerge contributes nothing from padding).

### `r_l` clamping

`r_l > num_windows * (W // 2)` is clamped to that ceiling; leftover carried into `r_{l+1}`. The Local Encoder's actual final length `L_actual` may differ slightly from `target_L`; surface `L_actual` from `_run_pass1` for tests.

### Cosine similarity zero-vector safety

Use `torch.nn.functional.cosine_similarity`'s built-in `eps` (default 1e-8). Nothing extra.

### Sampling guards

- `sample_compression_target_L`: clipped to `[round(0.4*N), round(0.6*N)]`. With `N=64, sigma_frac=0.05`, σ=3.2 → ~95% of mass already inside the clip range.
- `sample_amtm_mask` raises `ValueError` if `k > L` or `k < 0`.

### `<mask>` cold-start

Init the `<mask>` row of `embed.weight` with the same scheme as base rows (`nn.init.normal_(std=1/sqrt(D))`). It only sees gradient in Pass 3.

### Autograd through `S`

`S` is bool by contract — it carries no gradient. The differentiability of "which tokens merge" lives in the cosine scores from `grouping_embedding`, which feed the soft-assignment weights used in the keeper's size-weighted average (the *value* update path). Threading `S.detach()` into Pass 2 enforces "Pass 2 doesn't update φ via the value path."

### `torch.compile`

Sequence length is dynamic across steps (sampled `target_L`).

- Compile leaf sub-modules with `dynamic=True`. `MultiHeadSelfAttention` already uses `@torch.compiler.nested_compile_region`; keep that pattern.
- Compile the latent encoder/decoder stacks (fixed shape within a step).
- Do **not** compile `MergeDNA.forward` end-to-end.
- Tests assert per-region zero graph breaks via `torch._dynamo.explain`.

---

## 7. Test plan

Per `CLAUDE.md`: every test file checks numerical, shape, autograd, and `torch.compile` correctness; uses `parametrize` over `(device, dtype)` where `device ∈ {cpu} + ([cuda] if available)` and `dtype ∈ {fp32, bf16-autocast}`; uses `subtests` for invariant clusters; uses fixtures for the `tiny` config.

### Shared fixtures (`tests/conftest.py`)

```python
@pytest.fixture
def tiny_config(): ...                   # D=64, heads=4, layers=(2,2,2,2), W=8, vocab=5
@pytest.fixture
def model(tiny_config): ...              # constructed MergeDNA
@pytest.fixture(params=["cpu", pytest.param("cuda", marks=skipif_no_cuda)])
def device(request): ...
@pytest.fixture(params=["fp32", "bf16"])
def dtype_ctx(request): ...              # contextmanager toggling autocast
```

### File-by-file coverage

| File | What it covers |
|---|---|
| `test_source_matrix.py` | `init_source_matrix` shape/dtype/identity. Invariants after `compose`: column-sum = 1, row-sum ≥ 1. `unmerge(z, S)` matches `S.transpose(-1,-2) @ z.float()` for floats; same for bool masks. `unmerge` round-trip on identity-`S` returns input unchanged. |
| `test_merge.py` | `Bipartite` returns valid disjoint assignment (no token used twice as keeper or merger). `LocalToMeMerger` and `GlobalToMeMerger`: shape contract; column-sum-1 invariant on output `S`; gradient flows to `grouping_embedding.weight` (`.grad` non-zero after backward); deterministic under fixed seed. |
| `test_attention.py` | `local_attention(q,k,v,window=W)` matches a reference (reshape → SDPA → reshape) numerically. `proportional_attention(q,k,v,sizes=...)` matches SDPA-with-additive-log-size-bias; gradient flows correctly. |
| `test_transformer.py` | `ToMeLayer` threads `S` correctly across multiple stacked layers (both local and global compositions); `Transformer` (latent) shape contract. |
| `test_sampling.py` | `sample_compression_target_L`: empirical distribution centred at `N/2`, all samples in `[0.4N, 0.6N]`. `sample_amtm_mask`: empirical `P(j)` matches normalised `weights[j]` (Monte Carlo, n=10k, χ² tolerance); always exactly `k` `True` per row. |
| `test_losses.py` | `mtr_loss` matches `F.cross_entropy(logits.flatten(0,-2), x.flatten())`. `masked_mtr_loss` matches reference (manual selection by mask). |
| `test_model.py` | `MergeDNA.forward(x)` returns scalar loss; gradients reach every parameter (`assert p.grad is not None and p.grad.abs().sum() > 0` for all `p in model.parameters()`). `encode(x)` returns `(z'_L, S)` with correct shapes. Each pass method returns scalar loss in isolation. |
| `test_compile.py` | `MultiHeadSelfAttention`, `ToMeLayer`, `Transformer` (latent stack), `unmerge` each compile with `dynamic=True` and produce zero graph breaks (assert via `torch._dynamo.explain`). |
| `test_e2e.py` | Existing overfit-batch stub completed: 4 examples, `N=64`, 1000 SGD steps with `lr=0.1`; assert final loss `< 1e-3`. Parametrised over device only (BF16 not stable for an overfit-to-zero test). |

### Numerical-correctness conventions

- BF16 autocast tests use `torch.testing.assert_close(rtol=1e-2, atol=1e-2)`; FP32 uses defaults.
- All randomness seeded via `torch.manual_seed(0)` in test setup; sampling tests use `n=10000` and a chi-square tolerance instead of `assert_close` on probabilities.

### Out of scope for testing

- Real RefSeq data, FASTA loader, `DataLoader` correctness.
- Multi-GPU / DTensor.
- 100k-iter convergence.
- Performance / wall-clock — only correctness.

---

## 8. Open paper-level questions deferred (with chosen defaults)

| Paper-deferred | Default chosen here | Rationale |
|---|---|---|
| Grouping-embedding form | Single `nn.Linear(D, 64)` | Matches DTEM (affine, `d' ∈ {64,128}`); cheaper end. |
| Local-attention variant | Block-local | Simplest; orthogonal to the paper's central contribution. |
| Per-layer `r_l` schedule | Uniform split of `N − target_L` over 4 layers | Paper only pins down overall N → N/2. |
| `S` storage layout | Dense bool | Memory bound at `N=4096` is 8 MB per layer — fine for scope A. |
| `K` (AMTM mask budget) | `L // 2` | Mirrors the local-merge halving; configurable. |
| Variable-`L` Gaussian σ | `0.05 * N` | Concentrates ~95% of mass within `[0.4N, 0.6N]` clip range. |

---

## 9. Reference config for the overfit-a-batch test

```python
TINY = dict(
    D=64, num_heads=4, head_dim=16, mlp_ratio=4, dropout=0.0,
    local_encoder_layers=2, latent_encoder_layers=2,
    latent_decoder_layers=2, local_decoder_layers=2,
    window=8, vocab_size=5, max_len=64,
    grouping_dim=64, latent_loss_weight=0.25,
)
```

The "paper" config (`D=1024`, layers `4/20/4/2`, `window=16`, `N=4096`, 380M params) is documented in code comments but not exercised in the test suite for scope A.
