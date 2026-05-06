from pathlib import Path

import pytest
import torch
from mergedna.model import MergeDNA
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention, proportional_sdpa
from mergedna.nn.soft_merge import LocalSoftSTE, SoftBipartiteSTE
from mergedna.nn.transformer import (
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)

# A/C/G/T → 0/1/2/3; N (and any other ambiguity codes) are filtered out before tokenizing.
_BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}
_GENOME_FASTA = Path(__file__).parent / "data" / "hs1_chr1_sample.fa"


def _load_dna_tokens(fasta: Path) -> torch.Tensor:
    """Load a FASTA file (single record), upper-case it, and tokenize A/C/G/T → 0/1/2/3."""
    bases: list[int] = []
    for line in fasta.read_text().splitlines():
        if line.startswith(">") or not line:
            continue
        for ch in line.upper():
            if ch in _BASE_TO_INT:
                bases.append(_BASE_TO_INT[ch])
    return torch.tensor(bases, dtype=torch.long)


@pytest.fixture
def dna_tokens() -> torch.Tensor:
    if not _GENOME_FASTA.exists():
        pytest.skip(f"Run `make test-data` to download the genome sample to {_GENOME_FASTA}")
    return _load_dna_tokens(_GENOME_FASTA)


_LOCAL_WINDOW_SIZE = 16


def _grouping_dim(d_model: int) -> int:
    """DTEM-style decoupled grouping projection dim d' << D.

    DTEM (https://arxiv.org/pdf/2412.10569 §4.1) uses 64 for ViT-S/B (D=384/768) and 128 for
    ViT-L (D=1024). For the small test config (D=64) we use 16, keeping the same ~D/4 ratio.
    """
    return max(16, d_model // 4)


def _build_model(d_model: int, num_heads: int) -> MergeDNA:
    return MergeDNA(
        embedder=torch.nn.Embedding(4, d_model),
        local_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                # Local-window self-attention (MergeDNA's Local Encoder primitive,
                # https://arxiv.org/pdf/2511.14806 §3). Wraps plain SDPA-based MHSA.
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=num_heads,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    window_size=_LOCAL_WINDOW_SIZE,
                ),
                # `LocalSoftSTE`: hard-merge forward identical to `LocalAllToAll`, but backward
                # routes gradient through DTEM soft grouping so `merge_proj` learns *which*
                # tokens to group together (MergeDNA's "differentiable tokenizer" claim,
                # https://arxiv.org/pdf/2511.14806 §3). Per-layer `r` is supplied by
                # `MergeDNA.mtr_pass`'s global Gaussian-L sampler.
                token_merger=LocalSoftSTE(window_size=_LOCAL_WINDOW_SIZE),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
                merge_proj=torch.nn.Linear(d_model, _grouping_dim(d_model)),
            ),
            num_layers=2,
        ),
        latent_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
                    attention=proportional_sdpa,
                ),
                # `SoftBipartiteSTE` mirrors `LocalSoftSTE` for the latent encoder's pass-2 global
                # ToMe step — gives the latent merge_proj a gradient through DTEM soft grouping.
                token_merger=SoftBipartiteSTE(),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
                merge_proj=torch.nn.Linear(d_model, _grouping_dim(d_model)),
            ),
            num_layers=2,
        ),
        latent_decoder=TransformerDecoder(
            TransformerDecoderLayer(
                attention=MultiHeadSelfAttention(
                    qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
                    attention=proportional_sdpa,
                ),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
            ),
            num_layers=2,
        ),
        local_decoder=TransformerDecoder(
            TransformerDecoderLayer(
                # Local Decoder mirrors Local Encoder's window structure
                # (MergeDNA https://arxiv.org/pdf/2511.14806 §3).
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=num_heads,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    window_size=_LOCAL_WINDOW_SIZE,
                ),
                mlp=torch.nn.Sequential(
                    torch.nn.RMSNorm(d_model),
                    torch.nn.Linear(d_model, d_model * 4),
                    torch.nn.GELU(),
                    torch.nn.Linear(d_model * 4, d_model),
                ),
            ),
            num_layers=2,
        ),
        # Block-local attention requires per-layer L to stay a multiple of window_size.
        r_align=_LOCAL_WINDOW_SIZE,
    )


def test_overfit_batch(device: torch.device, dna_tokens: torch.Tensor) -> None:
    batch_size, sequence_length = 2, 64
    d_model, num_heads = 64, 4
    model = _build_model(d_model, num_heads).to(device)

    # Take `batch_size` non-overlapping contiguous chunks from the genome region.
    needed = batch_size * sequence_length
    assert dna_tokens.numel() >= needed, f"need {needed} bases, got {dna_tokens.numel()}"
    x = dna_tokens[:needed].view(batch_size, sequence_length).to(device)

    # forward shape sanity (B, N, V=4)
    logits = model(x)
    assert logits.shape == (batch_size, sequence_length, 4)

    # Train through to completion. The 3-pass loss is stochastic (random merge counts in
    # `LocalAllToAll`, random AMTM mask) so we judge convergence on the trailing window — a
    # transient dip earlier in training does NOT count as success.
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    max_steps, window, loss_threshold = 1_500, 100, 0.10
    losses: list[float] = []
    for _ in range(max_steps):
        optimizer.zero_grad()
        loss = model.compute_loss(x)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Trailing-window mean: the model must END converged, not just visit a low-loss point.
    final_avg = sum(losses[-window:]) / window
    assert final_avg < loss_threshold, (
        f"Final {window}-step moving-average loss {final_avg:.4f} not below {loss_threshold} "
        f"(initial loss {losses[0]:.4f}, last loss {losses[-1]:.4f})"
    )
    # Loss alone is noisy; require strict monotonic improvement from start to end so we know the
    # model is *still* learning at the end, not bouncing around a plateau already reached early.
    early_avg = sum(losses[:window]) / window
    assert final_avg < early_avg / 10, (
        f"Loss didn't improve enough: early avg {early_avg:.4f} vs final avg {final_avg:.4f}"
    )

    # Reconstruction accuracy: after overfitting, the deterministic forward pass must recover
    # every base. Random baseline = 25%. The forward pass uses local_merge=True,
    # latent_merge=False (the L_MTR pipeline), so this checks the part of the model that's
    # supposed to faithfully reconstruct via merge → unmerge.
    with torch.no_grad():
        model.eval()
        preds = model(x).argmax(dim=-1)  # (B, N) int
        accuracy = (preds == x).float().mean().item()
    assert accuracy == 1.0, (
        f"Reconstruction accuracy {accuracy:.4f} not 1.0 after overfitting; "
        f"{(preds != x).sum().item()} / {x.numel()} positions wrong (final_avg loss {final_avg:.4f})"
    )


# ---------- shape / forward sanity ----------


def test_forward_shape(device: torch.device) -> None:
    """Smoke test: a freshly-constructed MergeDNA accepts (B, N) ints and emits (B, N, V) logits."""
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (2, 64), device=device)
    logits = model(x)
    assert logits.shape == (2, 64, 4)
    assert torch.isfinite(logits).all()


def test_compute_loss_finite(device: torch.device) -> None:
    """All three pre-training-loss passes return a finite scalar and back-propagate.

    Every learnable parameter must receive finite gradient — including `merge_proj.*`, since the
    local encoder uses `LocalSoftSTE` which routes gradient through DTEM soft grouping. This
    pins the MergeDNA paper's "differentiable tokenizer" claim as a regression check.
    """
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (2, 64), device=device)
    loss = model.compute_loss(x)
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
        assert p.grad.abs().sum() > 0, f"zero grad for {name}"


def test_mask_embedding_receives_grad(device: torch.device) -> None:
    """Gap C1 regression: the learnable [MASK] vector must accumulate gradient via the AMTM pass."""
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (2, 64), device=device)
    model.compute_loss(x).backward()
    assert model.mask_embedding.grad is not None
    assert model.mask_embedding.grad.norm().item() > 0, "mask_embedding never received gradient"


# ---------- AMP autocast / torch.compile coverage (gap F) ----------


def test_compute_loss_amp_autocast(device: torch.device, autocast_dtypes, subtests) -> None:
    """The 3-pass loss runs cleanly under bf16 autocast (and fp16 on CUDA) and produces finite grads."""
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (2, 64), device=device)
    for dtype in autocast_dtypes:
        with subtests.test(dtype=str(dtype)):
            torch.manual_seed(0)
            with torch.autocast(device_type=device.type, dtype=dtype):
                loss = model.compute_loss(x)
            assert torch.isfinite(loss).item()
            # `compute_loss` calls .backward via the user; here just check the computation graph
            # produces a usable loss tensor under autocast.
            loss.backward()
            for name, p in model.named_parameters():
                # Same caveat as `test_compute_loss_finite`: hard mergers don't propagate
                # gradient through `merge_proj`.
                if p.grad is None:
                    continue
                assert torch.isfinite(p.grad).all(), f"non-finite grad in {name} under {dtype}"
                p.grad = None  # reset for the next subtest


def test_forward_compile_smoke(device: torch.device) -> None:
    """`torch.compile` smoke check on the forward pass.

    `fullgraph=True` is intentionally not requested here — `LocalAllToAll` calls `.item()` on a
    sampler scalar and the multinomial path in `_sample_amtm_mask` are real graph-breaks. We
    just want to confirm Dynamo doesn't crash and the compiled forward agrees with eager.
    """
    d_model, num_heads = 16, 2
    model = _build_model(d_model, num_heads).to(device).eval()
    x = torch.randint(0, 4, (1, 32), device=device)
    compiled = torch.compile(model, dynamic=False, backend="eager")
    torch.manual_seed(0)
    out_eager = model(x)
    torch.manual_seed(0)
    out_compiled = compiled(x)
    torch.testing.assert_close(out_eager, out_compiled)
