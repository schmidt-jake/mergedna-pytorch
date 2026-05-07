# MergeDNA §3 audit findings

Citations are `file:line` for code (the local repo unless noted) and "<paper> §x.y / Eq. n / p. n" for papers. DTEM reference implementation lives at `/tmp/dtem-ref/` (cloned from `movinghoon/dtem`); ToMe reference is `facebookresearch/ToMe`.

The audit covers four artifacts: the MergeDNA paper §3 (`papers/MergeDNA.pdf` pp. 2-4), the DTEM paper §2-3 (`papers/DTEM.pdf` pp. 3-5), the ToMe paper §3 (`papers/ToMe.pdf` pp. 2-4), and their reference implementations. The local repo's relevant files are `mergedna/model.py`, `mergedna/loss.py`, `mergedna/sampling.py`, `mergedna/nn/transformer.py`, `mergedna/nn/attention.py`, `mergedna/nn/merge.py`, `mergedna/nn/soft_merge.py`, `mergedna/nn/tokenizer.py`.

---

## 1. MergeDNA paper — internal inconsistencies, typos, hand-wavy parts

### 1.1 Eq. 1 (preliminary MLM loss) — notation mismatch

MergeDNA p. 2 defines $X = (x_1, \dots, x_N)$ with $x_i \in \mathcal{D}$ (base-level), then writes $\mathcal{L}_{MLM}(\theta) = -\frac{1}{L}\sum_{i=1}^{L}\log P(x_i \mid X*M; \theta)$. The summation index runs to $L$ but $x_i$ is base-level (so should run to $N$). The denominator $1/L$ is also inconsistent with a sum over $N$ positions. This is preliminary scene-setting (it's a generic MLM loss reference, not what MergeDNA actually optimizes), but it is internally inconsistent on the page.

### 1.2 Latent Decoder — "lightweight" vs. "symmetric"

MergeDNA p. 3 calls $\mathcal{E}_\omega$ a "lightweight Latent Decoder" in one sentence and "has a symmetric architecture to $\mathcal{E}_\psi$" in the next. Symmetry implies same depth and full attention; "lightweight" implies fewer/cheaper layers. Table 1 (p. 5) resolves it as encoder=20, decoder=4 — but only by reading numbers, not the §3 prose.

### 1.3 Local Decoder — "stack of local attention as the reverse of the Local Encoder"

MergeDNA p. 3 says $\mathcal{E}_\zeta$ "applies a stack of local attention (as the reverse of the Local Encoder) to refine local details". The Local Encoder interleaves local attention with merging, so "reverse" is ambiguous: per-layer un-merge interleaved with attention, or one boundary un-merge then a plain local-attention stack? The unnumbered equation $\tilde{Z}_N = \mathcal{S}^\top \hat{Z}_L$ on the same page suggests one boundary un-merge, but the prose leaves it open.

### 1.4 Soft merging — sum vs. weighted average

MergeDNA p. 3 says "one token ('keeper') absorbs the other ('merger') by adding their representations, **or** a weighted average". Sum and weighted-mean differ in whether layer-to-layer feature scale grows. Not pinned down.

### 1.5 "Continuous relaxation" + "top-$r_l$ selected" — describes both hard and soft simultaneously

Same paragraph (p. 3) says "Top-$r_l$ most similar token pairs in each window are selected to merge" (discrete argmax) and "This continuous relaxation of token merging ensures the operation is differentiable". The relaxation cannot be the top-$r_l$ itself; it must be in the adjacency / gradient path. The paper points to DTEM but doesn't restate the relaxation, leaving the actual differentiable mechanism implicit.

### 1.6 Bipartite vs. all-pairs

MergeDNA p. 3 says "each pair of tokens in a local window" — could mean any of $\binom{W}{2}$ pairs, or BSM's even/odd partition. The paper inherits ToMe's BSM only by reference ("builds upon ToMe").

### 1.7 Per-layer $r_l$ schedule

Eq. 5 takes $r_l$ as input but no formula is given. The text only says total compression averages $L=N/2$ with $L \in [0.4N, 0.6N]$ (p. 4). How $r_l$ is split across the local-encoder stack is unspecified.

### 1.8 Compression-ratio sampler

P. 4: "we **might** sample $L$ from a Gaussian distribution centered at $N/2$ (with the variance to ensure $L\in[0.4N,0.6N]$)". "Might" — the actual sampler is left underspecified. No explicit $\sigma$. No rule for how a sampled $L$ propagates to per-layer $r_l$.

### 1.9 Source-matrix shape evolution

MergeDNA writes $\mathcal{S} \in \{0,1\}^{L \times N}$ as the cumulative final shape and notes $\mathcal{S}^{(0)} = I_{N_0}$, but doesn't state intermediate shapes. With soft merging, is the intermediate $\mathcal{S}^{(l)}$ still $\{0,1\}$, or floats in $[0,1]$? The paper writes $\{0,1\}$ throughout but the relaxation language implies otherwise.

### 1.10 §3.4 selection round — "additional round" vs. replacement

P. 4: "we modify the latent encoder $\mathcal{E}_\psi$ to forward an additional round and select a smaller number $K$ of salient tokens". Whether the global-ToMe pass *replaces* or runs *in addition to* the regular Eq. 3 pass is left ambiguous in §3.4 prose. Eq. 8 with three separate forward passes implies in addition, but only by inference.

### 1.11 $P_L(j)$ formula — genuinely ambiguous; the paper's qualitative claim does not disambiguate

P. 4: "we assign each latent group $i$ a weight inversely proportional to its size, e.g., $w_i = 1/g_i$. For each token $j$ that belongs to group $i$, we set $P_L(j) \propto w_i/g_i$, and choose the normalizing constant such that $\sum_{j=1}^L P_L(j) = 1$. This yields a probability vector $P_L \in \mathbb{R}^L$ over the local tokens, where tokens in large merged groups (large $g_i$) receive low probability and tokens in singleton or small groups receive higher probability."

Two readings of the formula:

- **Literal**: $P_L(j) \propto w_i/g_i = 1/g_i^2$. Per-group total mass = $g_i \cdot (1/g_i^2) = 1/g_i$ (small groups get *more* total mass — matches a "group-importance" framing where $w_i$ controls how much mass *the group* attracts). For $g = [1,1,1,5]$: per-token prob $\approx [0.31, 0.31, 0.31, 0.025, \dots, 0.025]$.
- **Typo-corrected**: $P_L(j) \propto w_i = 1/g_i$. Per-group total mass = $g_i \cdot (1/g_i) = 1$ (uniform across groups; the per-token weight equals the group weight). For $g = [1,1,1,5]$: per-token prob $\approx [0.25, 0.25, 0.25, 0.05, \dots, 0.05]$.

The paper's qualitative description ("tokens in large merged groups … receive low probability and tokens in singleton or small groups receive higher probability") is a **per-token** statement and is satisfied by both readings — both formulas are monotonically decreasing in $g_i$ at the per-token level. The qualitative claim does not disambiguate.

The disambiguating consideration is structural: under the literal reading, the introduced "group weight" $w_i$ corresponds to the per-group total sampling mass (semantically clean — "we assign each group a weight" is true at the group level). Under the typo-corrected reading, $w_i$ is just notational shorthand for the per-token weight (semantically rougher — the "group weight" never functions as a group-level quantity). Neither is conclusively right; the paper is hand-wavy on this point. (My earlier audit overstated the case for the literal reading; the qualitative description does not, by itself, support one over the other.)

### 1.12 Eq. 7 (AMTM loss) — $1/K$ is not a mean

$\mathcal{L}_{AMTM}(\theta) = -\frac{1}{K}\sum_{i: M_N(i)=1}\log P(\tilde{X}_i \mid X*M_N; \theta)$. The sum is over base-level positions where $M_N=1$; the count of such positions is $\sum_{i \in \text{masked-}L} g_i$, which is in general $\geq K$ (it equals $K$ only if every masked latent token is a singleton). So the $1/K$ factor doesn't make the loss a mean over its summands.

### 1.13 $K$ for AMTM mask budget — coupled to latent depth without justification

P. 4: "we then sample exactly $K$ tokens without replacement". This $K$ is the same $K$ as the latent-ToMe output length. Coupling mask budget to latent depth is never argued for.

---

## 2. DTEM paper — internal inconsistencies vs. its own released code

### 2.1 Eq. 6 has one temperature; the released code has two

DTEM §3.2 Eq. 6 (p. 4): $A^t = \sigma(S^t / \tau)$. Single temperature $\tau$.

Released code at `dtem/dtem.py:113-148` (`_select`) has TWO temperatures:

- Line 124: `_x = _x / self.tau1` — applied once before the iteration loop.
- Line 130: `F.softmax(_x.view(B, -1) / self.tau2, dim=-1)` — applied inside each iteration.

Both default to $0.1$ (`train.py:58-59`). At defaults, the first iteration's softmax sees $\text{scores} / (0.1 \cdot 0.1) = 100\cdot \text{scores}$ — very sharp. Paper Eq. 6 has no equivalent of `tau1`.

### 2.2 §3.2 has no top-$k_2$ pre-mask; the released code does

DTEM §3.2 (Eqs. 6-8) operates on the full $|A|\times|B|$ score plane.

Released code at `dtem/dtem.py:120-121`:

```
_idx = x.argsort(dim=-1, descending=True)[..., :self.k2]
_x = x.gather(dim=-1, index=_idx)
```

applies a hard top-$k_2 = 3$ pre-mask per A-row (default `k2=3` at `train.py:57`). This is applied **before** the iterative soft-grouping loop, so the relaxation operates on a $|A| \times 3$ plane rather than the full $|A| \times |B|$ plane. Not in the paper.

### 2.3 §3.4 "alternating updates" claim — released code doesn't alternate

DTEM §3.4 (p. 5) "Training" paragraph: "we alternate updates between the embedding layers and ViT parameters to save computation. Specifically, when updating the ViT parameters, we fix the embedding layers and use the discretized grouping and merging operators ... when updating the embedding modules, we apply the soft grouping and merging operators while fixing the ViT parameters".

Released code at `train.py:153-226` is a single-loss / single `loss.backward()` (line 201) / single `optimizer.step()` (line 225) loop with one `AdamW` (line 341). The *only* decoupling is in `DTEMLinear.forward` at `dtem/dtem.py:39-47`: `out2 = self.metric_layer(input.detach())` — metric features carry no gradient into upstream activations. Both parameter groups update on every step from one backward. The paper's "alternate updates" framing oversells what the code does.

---

## 3. MergeDNA paper ↔ local repo

### 3.1 $P_L(j)$ formula — local repo uses $1/g_i$, paper literal is $1/g_i^2$

MergeDNA p. 4 literal: $P_L(j) \propto w_i/g_i = 1/g_i^2$.

Local repo `mergedna/model.py:350-352`:

```
g = S_latent.sum(dim=-1).clamp_min(1).float()
l_to_k = S_latent.int().argmax(dim=-2)
weights = (1.0 / g).gather(dim=-1, index=l_to_k)
```

gives $P_L(j) \propto 1/g_i$ — the typo-corrected reading from §1.11. Both readings satisfy the paper's qualitative description that "tokens in large merged groups receive low probability", so neither is uniquely correct on the paper text alone. Per-group sampling mass differs (literal: small groups attract more total mass; local repo: equal mass per group, more tokens per token in small groups), and the two formulas peak the per-token distribution by different amounts. This is a real numerical divergence from the paper's literal formula; whether it's a bug depends on which reading you take to be the paper's intent.

### 3.2 Eq. 7 normalization — local repo uses $1/|M_N|$, not $1/K$

MergeDNA p. 4 Eq. 7: $\mathcal{L}_{AMTM} = -\frac{1}{K}\sum_{i: M_N(i)=1}\log P(\tilde{X}_i \mid \cdots)$.

Local repo `mergedna/loss.py:80`: `F.cross_entropy(logits_p3[mask_n], targets[mask_n])` uses default mean reduction, which normalizes by `mask_n.sum() = sum_{i in masked-L} g_i`, not $K$. The local repo's choice is the mathematically natural one (a mean over the summands); the paper's literal $1/K$ is not a mean (per §1.12).

### 3.3 AMTM mask budget $K$ — local repo decouples from latent depth

MergeDNA p. 4 implies $K$ for masking equals $K$ for latent ToMe (the latent encoder's post-merge output length).

Local repo `mergedna/model.py:319-320` and `mergedna/loss.py:36-37`: `k = max(1, round(mask_ratio * n))` with default `mask_ratio = 0.15`. The mask budget is set as a fraction of $N$, not the latent depth $K$. The "paper-spec coupling to latent depth" is exposed as `k=None` in `_sample_amtm_mask` (`model.py:336`), which then defaults to `S_latent.size(-2)` — but this is not the default the loss actually invokes.

### 3.4 Tokenizer ordering — local repo is `A,C,G,T`, paper writes `A,T,C,G`

MergeDNA p. 2: $\mathcal{D} = \{A, T, C, G\}$.

Local repo `mergedna/nn/tokenizer.py:25`: `vocab=["A", "C", "G", "T"]`. Different ID assignment (id 1 = C in local, id 1 = T in paper). The mapping is arbitrary and consistent within the local repo, but the labels differ.

### 3.5 Pre-LN vs. post-LN — paper unspecified, local repo uses pre-LN

MergeDNA §3 doesn't pin down LN placement. Local repo `mergedna/nn/transformer.py:16` says "the attention and MLP modules must perform their own layer normalization" — pre-LN by convention. Consistent with the LLaMA reference at MergeDNA §4.1 but not stated in §3.

### 3.6 Position encoding — paper unspecified, local repo defaults to sinusoidal

MergeDNA §3 doesn't specify position encoding. Local repo `mergedna/model.py:61` defaults to `SinusoidalPE()`. The LLaMA reference at §4.1 implies RoPE; the local repo's `README.md:20` lists RoPE/ALiBi as NYI.

### 3.7 MASK token — paper uses $X*M$, local repo uses learnable embedding

MergeDNA p. 2 writes $X*M$ without specifying the mask substitution mechanism. Local repo `mergedna/model.py:72,131` allocates a learnable $D$-vector outside the embedding table and substitutes it in `_embed`. BERT-style; reasonable choice.

### 3.8 Bipartite vs. all-pairs — paper unspecified, local repo defaults to BSM

MergeDNA p. 3 says "each pair ... in a local window". Local repo defaults to BSM (`LocalSoftSTE` → `LocalBipartite` at `merge.py:243`); `LocalAllToAll` exists at `merge.py:334` as an alternative. Reasonable default given "builds upon ToMe".

### 3.9 Per-layer $r_l$ — paper unspecified, local repo uses uniform-with-carryover

MergeDNA p. 4 specifies overall $L$ but not per-layer $r_l$. Local repo `mergedna/sampling.py:43-77` (`uniform_r_schedule`) uniformly distributes $N - L$ across layers with overflow carry-forward and an `align` parameter for window divisibility. Reasonable default.

### 3.10 Compression sampler $\sigma$ — paper unspecified, local repo uses $0.05N$

MergeDNA p. 4 says "Gaussian centered at $N/2$ with variance to ensure $L \in [0.4N, 0.6N]$" — no explicit $\sigma$. Local repo `mergedna/sampling.py:21,35` uses `sigma_frac = 0.05` (i.e. $\sigma = 0.05N$), which puts ~95% of mass inside the clip range.

### 3.11 Pass 2's $\theta\setminus\{\phi\}$ contract — paper says "not updated", local repo uses `.detach()`

MergeDNA p. 4 says "the Local Encoder is held fixed ($\phi$ is not updated in this step)". Local repo `mergedna/loss.py:67-72` enforces this with explicit `.detach()` on every output of pass 1 going into pass 2 (`z_after_local.detach()`, `local_sms_det = [s.detach() ... for s in local_sms]`, `counts_at_L.detach()`). This is *stronger* than "not updated" — the gradient genuinely cannot flow back into $\phi$ via the pass-2 loss term, regardless of optimizer state. Faithful and possibly more correct than the paper's prose.

### 3.12 Pass 1 / Pass 2 share local-encoder forward — paper doesn't say

MergeDNA Eq. 8 says "three forward passes". The local repo only runs $\mathcal{E}_\phi$ twice: once for passes 1+2 (pass 2 reuses pass 1's output, detached) and once for pass 3 with the masked input. `mergedna/loss.py:58-72`. Optimization not in the paper.

### 3.13 Latent encoder's "global ToMe" run only in pass 2 — local repo is faithful, paper is implicit

MergeDNA implies $\mathcal{E}_\psi$ runs ToMe only in the §3.4 "additional round". Local repo:

- `mtr_pass` calls `latent_encoder(merge_tokens=False)` (`model.py:267`) — pass 1, no merge.
- `latent_mtr_pass` calls `latent_encoder(merge_tokens=True, ...)` (`model.py:289`) — pass 2, merge.
- `amtm_pass` → `forward` → `_encode` calls `latent_encoder(merge_tokens=False)` (`model.py:168`) — pass 3, no merge.

Faithful.

### 3.14 Register tokens — local repo extension not in paper

`mergedna/model.py:42-48,72-103` adds learnable register tokens prepended at the latent boundary, with block-diagonal source-matrix extension (`merge.with_identity_prefix`, `merge.py:110-130`). Default `num_register_tokens=0` so paper-default behavior is unchanged.

---

## 4. DTEM paper ↔ local repo

### 4.1 §3.1 decoupled embedding — local repo matches

DTEM §3.1 Eq. 4-5 (p. 4): per-block projection $z_i = f(x_i; \phi_l)$ with $d' \ll d$. Local repo's `merge_proj=torch.nn.Linear(d_model, _grouping_dim(d_model))` (`tests/model_test.py`) implements this. Faithful.

### 4.2 §3.2 soft grouping — local repo matches paper math (but not paper code; see §5.1, §5.2)

DTEM §3.2 Eqs. 6-8 (p. 4):

- Eq. 6: $A^t = \sigma(S^t/\tau)$ (joint softmax over the $|A|\times|B|$ plane — paper is explicit "$\sigma$ denotes the global softmax function")
- Eq. 7: $s^{t+1}_{ij} = s^t_{ij} + \log(1 - \sum_{j\in B} a^t_{ij})$
- Eq. 8: $\tilde{e}_{ij} = a^*_{ij} / \max(1, \text{sg}(\sum_j a^*_{ij}))$

Local repo `mergedna/nn/soft_merge.py:23-68` (`soft_grouping`):

- Line 60: `a_flat = (s.flatten(-2) / tau).softmax(dim=-1)` — joint softmax. ✓
- Lines 63-64: `s = s + (1.0 - a_row_sum).log()` with `a_row_sum = a_t.sum(dim=-1, keepdim=True)`. ✓
- Lines 66-67: `a_total / row_total.detach().clamp_min(1.0)`. ✓ (`clamp_min(1.0)` matches `max(1, ·)`, `.detach()` matches `sg(·)`).

Faithful to paper-math.

### 4.3 §3.3 soft merging — local repo does NOT match

DTEM §3.3 Eqs. 9-10 (p. 5):

- Eq. 9: $\hat{x}_j \leftarrow \frac{m_j x_j + \sum_{i \in A} \tilde{e}_{ij} m_i x_i}{m_j + \sum_{i \in A} \tilde{e}_{ij} m_i}$, $\hat{m}_j \leftarrow m_j + \sum_{i \in A} \tilde{e}_{ij} m_i$
- Eq. 10: $\hat{m}_i \leftarrow m_i (1 - \sum_{j \in B} \tilde{e}_{ij})$

DTEM §3.4 (p. 5) is explicit that "since our continuous merging operators do not reduce the number of tokens during training, we alternate updates ...". So during DTEM training the sequence stays length $N$ — A-tokens stay alive with reduced size.

Local repo's `LocalSoftSTE` and `SoftBipartiteSTE` (`mergedna/nn/soft_merge.py:92-196`) do hard length-reducing forward (BSM via `LocalBipartite` / `Bipartite`) with a soft-adjacency proxy *only* in the backward pass (`_build_ste_proxy` at `soft_merge.py:71-89`). A-tokens are dropped (absorbed into B); the size update for A-tokens via $m_i(1 - \sum_j \tilde{e}_{ij})$ does not occur. **Architectural deviation.**

The deviation is defensible because **MergeDNA paper §3.3 prose actually describes hard-length-reducing merging** ("Tokens not selected for merging pass through unchanged to the next layer" — implies length reduces) rather than DTEM's true-soft mechanism. So the local repo is more faithful to MergeDNA-paper than to DTEM-paper, even though MergeDNA cites DTEM. This is a knot in the paper-citation chain, not necessarily a bug.

---

## 5. DTEM released code ↔ local repo (substantive divergences)

### 5.1 Two temperatures vs. `prescale + tau`

DTEM `dtem/dtem.py:124,130`: applies `tau1` once before loop (`/ self.tau1`), `tau2` inside loop (`/ self.tau2`). Both default 0.1 → first-iteration logits = `100·scores` (sharp).

Local repo `mergedna/nn/soft_merge.py:30,46`: applies `prescale` once (`s = prescale * scores.float()`), `tau` inside loop (`(s.flatten(-2) / tau).softmax(...)`). Both default 0.1 → first-iteration logits = `1·scores` (smooth).

Effective difference: ~100× smoother at default settings. Substantive numerical divergence.

### 5.2 No top-$k_2$ pre-mask in local repo

DTEM `dtem/dtem.py:120-121`: hard top-$k_2 = 3$ argsort/gather mask before the iterative soft-grouping loop (so each A-row only has 3 candidate B-tokens).

Local repo's `soft_grouping` operates on the full $|A|\times|B|$ plane with no equivalent gating.

### 5.3 STE vs. true soft merge during training

DTEM `dtem/dtem.py:150-191` (`_merge_train`):

- Line 171: `xb = wb[..., None] * xb + assign.transpose(-1, -2) @ (wa[..., None] * xa)` — Eq. 9 numerator, exactly.
- Line 172: `wb = wb + (assign.transpose(-1, -2) @ wa[..., None])[..., 0]` — Eq. 9 denominator size update for B.
- Line 174: `wa = wa * (tmp + (torch.clamp(tmp, min=0., max=1.) - tmp).detach())` with `tmp = 1 - assign.sum(dim=-1)` — Eq. 10 size update for A.
- Lines 178-179: `w = torch.cat([wa, wb], dim=-1); nx = torch.cat([xa, xb], dim=1)` — A and B both kept alive.
- The only `.detach()` in `_merge_train` is the clamp-guard wrapper on line 174 around `wa`, NOT a forward/backward STE split.

Local repo `mergedna/nn/soft_merge.py:71-196` (`_build_ste_proxy`, `LocalSoftSTE`, `SoftBipartiteSTE`):

- Hard length-reducing forward via `LocalBipartite` / `Bipartite`.
- Soft-adjacency proxy only in backward (the `(soft_sm + (hard - soft_sm).detach())` STE pattern at `soft_merge.py:89`).

Real architectural divergence (already covered in §4.3 vs. paper; this entry verifies divergence at the code level too).

### 5.4 Length reduction during training: actual vs. bookkeeping

DTEM trains at full length $N$; "length reduction" is bookkeeping via a downstream prefix counter `n - r` (`dtem/dtem.py:191`). Subsequent layers consume the prefix counter and operate only on the first `n` positions of a still-$N$-long tensor.

Local repo training reduces tensor length per merge layer.

### 5.5 Misleading claim in the local repo's docstring

Local repo `mergedna/nn/soft_merge.py:48-49` docstring: "`tau = 0.1`, `prescale = 0.1` are DTEM's defaults (<https://arxiv.org/pdf/2412.10569> §4.1)". DTEM's defaults are `tau1 = 0.1`, `tau2 = 0.1`, and `k2 = 3` (DTEM `train.py:57-59`). The local repo doesn't use a single `tau` and a `prescale`; DTEM doesn't have a `prescale`. Citing §4.1 for "the defaults" is also imprecise — those defaults are in the released code's `train.py`, not §4.1 of the paper. The docstring should be updated.

### 5.6 What matches between DTEM code and local repo

- Alternating partition (DTEM `dtem/dtem.py:160-162` uses `x[..., 1:n:2, :]` and `x[..., 2:n:2, :]` — matches local repo's even/odd partition modulo a CLS-token offset).
- `metric_layer` decoupled from main features via `.detach()` on input (DTEM `dtem.py:46`); local repo's `merge_proj` is applied on the layer's pre-merge `x` (`transformer.py:60`) without an explicit `.detach()` on its input — but `merge_proj` is a *separate* `nn.Linear` so gradient through `merge_proj` doesn't update the qkv path either way. Effectively equivalent decoupling, different mechanism.

---

## 6. ToMe paper ↔ ToMe released code

Verified faithful on every checked point:

- Alternating partition: `tome/merge.py:54` (`metric[..., ::2, :]`, `metric[..., 1::2, :]`) ↔ ToMe Tab. 1e (alternating wins). ✓
- Proportional attention `+ log(s)` before softmax: `tome/patch/timm.py:84-88` ↔ ToMe Eq. 1. ✓
- Size update `merge(size, mode="sum")`: `tome/merge.py:204-216` ↔ ToMe §3 "tracking token size". ✓
- Weighted-mean combining as default: `tome/merge.py:212-215` (`merge(x*size, mode="sum") / merge(size, mode="sum")`) ↔ ToMe Tab. 1d (weighted avg wins). ✓
- $r$ schedule configurable (constant, linear ramp, per-layer): `tome/utils.py:80-106` (`parse_r`) ↔ ToMe §3 strategy paragraph. ✓

Nothing to flag.

---

## 7. ToMe released code ↔ local repo

### 7.1 Output ordering (cosmetic, downstream-equivalent)

ToMe `tome/merge.py:80`: `torch.cat([unm, dst], dim=1)` — output is `[unmerged-A | merged-B]`, with original positional info recoverable only via the saved `unm_idx` / `src_idx` / `dst_idx`.

Local repo `mergedna/nn/merge.py:194-197` (`Bipartite.__call__`): `n_to_l[..., 0::2] = a_slots; n_to_l[..., 1::2] = arange(Sb)` — interleaved, A-tokens at even output slots, B-tokens at odd output slots.

Different output layouts but downstream-equivalent because the source matrix tracks each input position's destination slot. Worth noting if you debug by inspecting raw post-merge tensors and expect the ToMe layout.

### 7.2 What matches

- Alternating partition (ToMe `merge.py:54`, local `merge.py:172-173,279-280`). ✓
- Proportional attention (ToMe `timm.py:84-88`, local `transformer.py:140-145` — both add `log(s)` pre-softmax via `attn_mask`). ✓
- Size update via cumulative product (ToMe `merge_wavg`, local `transformer.py:158-159` — `counts = (source_matrix.float() @ counts.unsqueeze(-1)).squeeze(-1)` is equivalent to ToMe's `merge(size, mode="sum")`). ✓
- Weighted-mean combining as default (ToMe `merge_wavg`, local `merge.py:46-58` with `reduce="weighted_mean"` invoked at `transformer.py:60`). ✓
- Configurable per-layer $r$ (ToMe `parse_r`, local `mergedna/sampling.py:43-77` `uniform_r_schedule`). ✓

---

## 8. Summary table of all enumerated inconsistencies

| # | Where | What | Severity |
|---|---|---|---|
| 1.1 | MergeDNA Eq. 1 | $L$ vs. $N$ summation index mismatch | cosmetic (preliminary) |
| 1.2 | MergeDNA p. 3 | "lightweight" vs. "symmetric" Latent Decoder | mild |
| 1.3 | MergeDNA p. 3 | "stack of local attention as the reverse" — un-merge per layer or once? | impl-affecting |
| 1.4 | MergeDNA p. 3 | Soft merging: sum or weighted average? | impl-affecting |
| 1.5 | MergeDNA p. 3 | "Continuous relaxation" + hard top-$r_l$ — what relaxation? | impl-affecting |
| 1.6 | MergeDNA p. 3 | "each pair in a window" — bipartite or all? | impl-affecting |
| 1.7 | MergeDNA p. 3 | Per-layer $r_l$ schedule unspecified | impl-affecting |
| 1.8 | MergeDNA p. 4 | "Might sample from Gaussian" — no $\sigma$, no per-layer rule | impl-affecting |
| 1.9 | MergeDNA p. 3 | $\mathcal{S}^{(l)}$ shape evolution + bool vs. float under relaxation | impl-affecting |
| 1.10 | MergeDNA p. 4 | "Additional round" vs. replacement — ambiguous | impl-affecting |
| 1.11 | MergeDNA p. 4 | $P_L(j) \propto w_i/g_i$ — both literal and typo-corrected readings satisfy the qualitative claim | ambiguity |
| 1.12 | MergeDNA Eq. 7 | $1/K$ doesn't make a mean over summands | numerical |
| 1.13 | MergeDNA p. 4 | $K$ for mask coupled to latent depth — unjustified | hyperparameter-affecting |
| 2.1 | DTEM paper Eq. 6 vs. code | One $\tau$ vs. two (`tau1`, `tau2`) | numerical (~100×) |
| 2.2 | DTEM paper §3.2 vs. code | Top-$k_2$ pre-mask in code, not in paper | algorithmic |
| 2.3 | DTEM paper §3.4 vs. code | "Alternating updates" — code does single-step | algorithmic |
| 3.1 | MergeDNA p. 4 vs. local | $P_L(j) \propto 1/g_i$ in local, $1/g_i^2$ in paper literal — paper qualitative claim doesn't disambiguate | numerical |
| 3.2 | MergeDNA Eq. 7 vs. local | Local divides by $|M_N|$, paper by $K$ | numerical |
| 3.3 | MergeDNA p. 4 vs. local | Local mask budget = `mask_ratio·N`, paper = latent depth | hyperparameter |
| 3.4 | MergeDNA p. 2 vs. local | Tokenizer `A,T,C,G` vs. `A,C,G,T` | cosmetic |
| 3.5 | MergeDNA p. 3 vs. local | Pre-LN vs. post-LN — paper unspecified | choice |
| 3.6 | MergeDNA p. 3 vs. local | Position encoding — paper unspecified, local sinusoidal | choice |
| 3.7 | MergeDNA p. 2 vs. local | MASK substitution — paper unspecified, local learnable embedding | choice |
| 3.8 | MergeDNA p. 3 vs. local | BSM vs. all-pairs — paper unspecified | choice |
| 3.9 | MergeDNA p. 3 vs. local | Per-layer $r_l$ schedule — paper unspecified | choice |
| 3.10 | MergeDNA p. 4 vs. local | Compression sampler $\sigma = 0.05N$ — paper unspecified | choice |
| 3.11 | MergeDNA p. 4 vs. local | $\theta\setminus\{\phi\}$ via `.detach()` (stronger) vs. "not updated" | strengthening |
| 3.12 | MergeDNA Eq. 8 vs. local | Three forwards — local shares passes 1+2's $\mathcal{E}_\phi$ output | optimization |
| 3.14 | none vs. local | Register tokens — local extension not in paper | extension |
| 4.3 | DTEM Eq. 9-10 vs. local | Local STE; DTEM true-soft (A keeps living) | architectural |
| 5.1 | DTEM code vs. local | Two temperatures vs. `prescale + tau`, ~100× sharpness gap | numerical |
| 5.2 | DTEM code vs. local | Top-$k_2$ mask absent in local | algorithmic |
| 5.3 | DTEM code vs. local | STE vs. true soft merge during training | architectural |
| 5.4 | DTEM code vs. local | DTEM trains at full length, local reduces | architectural |
| 5.5 | local docstring | `soft_merge.py:48-49` cites DTEM §4.1 inaccurately | doc bug |
| 7.1 | ToMe code vs. local | Concatenated `[A \| B]` vs. interleaved layout | cosmetic |

Severity legend: *cosmetic* = no behavioral effect, *mild* = prose-level, *choice* = paper underspecified, *numerical* = changes loss values, *algorithmic* = different operations, *architectural* = different data flow, *hyperparameter* = different default scale, *strengthening* = code is stricter than paper text, *extension* = code adds something paper doesn't have, *doc bug* = docstring is wrong.

---

## 9. Recommendations (out of scope for the audit, included as flags)

1. Decide on the literal ($1/g_i^2$) vs. typo-corrected ($1/g_i$) reading of $P_L(j)$ (item 1.11 / 3.1). The paper's qualitative description supports both, so this is a paper-intent question rather than a paper-vs.-code bug. Align the code to whichever you decide is intended; if neither side has a strong empirical reason to prefer one, the current code's $1/g_i$ is a defensible default.
2. Fix the docstring at `soft_merge.py:48-49` (item 5.5) — DTEM doesn't have a single `prescale`; it has `tau1`, `tau2`, and `k2`.
3. Decide whether to add a "DTEM-faithful" mode (true soft merge with A-tokens kept alive at reduced size) for fidelity to the cited reference. The current STE approach is the more natural reading of MergeDNA prose; DTEM-faithful would require keeping the sequence at full length during merging-layer forward, which is a non-trivial refactor.
4. Decide whether to expose `tau1` + `tau2` + `k2` as configurable hyperparameters in `soft_grouping` to enable matching DTEM's released defaults.
5. Update `README.md` "Design decisions" section (currently says "NYI") to enumerate items 3.5-3.10 and the §4.3 / §5.x divergences.
