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
from mergedna.utils import init_weights


def _grouping_dim(d_model: int) -> int:
    """DTEM-style decoupled grouping projection dim d' << D.

    DTEM (https://arxiv.org/pdf/2412.10569 §4.1) uses 64 for ViT-S/B (D=384/768) and 128 for
    ViT-L (D=1024). For the small test config (D=64) we use 16, keeping the same ~D/4 ratio.
    """
    return max(16, d_model // 4)


def _build_model(d_model: int, num_heads: int, *, window_size: int = 16) -> MergeDNA:
    model = MergeDNA(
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
                    window_size=window_size,
                ),
                # `LocalSoftSTE`: hard-merge forward identical to `LocalAllToAll`, but backward
                # routes gradient through DTEM soft grouping so `merge_proj` learns *which*
                # tokens to group together (MergeDNA's "differentiable tokenizer" claim,
                # https://arxiv.org/pdf/2511.14806 §3). Per-layer `r` is supplied by
                # `MergeDNA.mtr_pass`'s global Gaussian-L sampler.
                token_merger=LocalSoftSTE(window_size=window_size),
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
                    window_size=window_size,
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
        r_align=window_size,
    )
    init_weights(model)
    return model


@pytest.mark.slow
def test_overfit_batch(device: torch.device, dna_tokens: torch.Tensor) -> None:
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 64, 4
    model = _build_model(d_model, num_heads).to(device)

    # Take `batch_size` non-overlapping contiguous chunks from the genome region.
    needed = batch_size * sequence_length
    assert dna_tokens.numel() >= needed, f"need {needed} bases, got {dna_tokens.numel()}"
    x = dna_tokens[:needed].view(batch_size, sequence_length).to(device)

    # forward shape sanity (B, N, V=4)
    logits = model(x)
    assert logits.shape == (batch_size, sequence_length, 4)

    # Train through to completion. The 3-pass loss is stochastic (random AMTM mask, random
    # variable-rate compression target each step), so the loss has a non-zero noise floor even
    # after the model perfectly reconstructs the batch — accuracy is the strict signal here, the
    # loss bound is just a sanity check that descent actually happened.
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    max_steps, window, loss_threshold = 1_500, 100, 1.0
    losses: list[float] = []
    for _ in range(max_steps):
        optimizer.zero_grad()
        loss = model.compute_loss(x)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    final_avg = sum(losses[-window:]) / window
    early_avg = sum(losses[:window]) / window
    assert final_avg < loss_threshold, (
        f"Final {window}-step moving-average loss {final_avg:.4f} not below {loss_threshold} "
        f"(initial loss {losses[0]:.4f}, last loss {losses[-1]:.4f})"
    )
    # Sanity: trailing window must be at least 5x smaller than the early window so we know the
    # model trained, not just bounced around an early plateau.
    assert final_avg < early_avg / 5, (
        f"Loss didn't improve enough: early avg {early_avg:.4f} vs final avg {final_avg:.4f}"
    )

    # Reconstruction accuracy: after overfitting, the deterministic forward pass must recover
    # every base. Random baseline = 25%. This pins that the merge -> unmerge pipeline can carry
    # enough information end-to-end to perfectly reproduce the input.
    with torch.inference_mode():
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
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    logits = model(x)
    assert logits.shape == (batch_size, sequence_length, 4)
    assert torch.isfinite(logits).all()


def test_compute_loss_finite(device: torch.device, subtests) -> None:
    """All three pre-training-loss passes return a finite scalar and back-propagate.

    Every learnable parameter must receive finite gradient — including `merge_proj.*`, since the
    local encoder uses `LocalSoftSTE` which routes gradient through DTEM soft grouping. This
    pins the MergeDNA paper's "differentiable tokenizer" claim as a regression check.
    """
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    loss = model.compute_loss(x)
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    loss.backward()
    for name, p in model.named_parameters():
        with subtests.test(param=name):
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().sum() > 0


def test_mask_embedding_receives_grad(device: torch.device) -> None:
    """Regression: the learnable [MASK] vector must accumulate gradient via the AMTM pass."""
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    model.compute_loss(x).backward()
    assert model.mask_embedding.grad is not None
    assert model.mask_embedding.grad.norm().item() > 0, "mask_embedding never received gradient"


# ---------- AMP autocast / torch.compile coverage ----------


def test_compute_loss_amp_autocast(device: torch.device, autocast_dtypes, subtests) -> None:
    """The 3-pass loss runs cleanly under bf16 autocast (and fp16 on CUDA) and produces finite grads."""
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    for dtype in autocast_dtypes:
        with subtests.test(dtype=str(dtype)):
            torch.manual_seed(0)
            with torch.autocast(device_type=device.type, dtype=dtype):
                loss = model.compute_loss(x)
            assert torch.isfinite(loss).item()
            loss.backward()
        for name, p in model.named_parameters():
            with subtests.test(dtype=str(dtype), param=name):
                if p.grad is None:
                    continue
                assert torch.isfinite(p.grad).all()
            p.grad = None  # reset for the next dtype


def test_forward_compile_smoke(device: torch.device) -> None:
    """`torch.compile` smoke check on the forward pass.

    `fullgraph=True` is intentionally not requested here — `LocalAllToAll` calls `.item()` on a
    sampler scalar and the multinomial path in `_sample_amtm_mask` are real graph-breaks. We
    just want to confirm Dynamo doesn't crash and the compiled forward agrees with eager.
    """
    batch_size, sequence_length = 4, 128
    d_model, num_heads = 16, 2
    model = _build_model(d_model, num_heads).to(device).eval()
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    compiled = torch.compile(model, dynamic=False, backend="eager")
    torch.manual_seed(0)
    out_eager = model(x)
    torch.manual_seed(0)
    out_compiled = compiled(x)
    torch.testing.assert_close(out_eager, out_compiled)


def test_topk_merger_compile_dynamic(device: torch.device) -> None:
    """`torch.compile(..., dynamic=True)` smoke check for the topk merger's path-compression loop.

    Two inputs of different S must compile through the same artifact under `dynamic=True`.
    Pre-fix, the path-compression `for _ in range(ceil(log2(S))+1)` forced a recompile per S;
    the fixed-step unroll (`_PATH_COMPRESSION_STEPS`) lets one compiled artifact cover both.

    Scoped to the merger because the rest of the model has independent data-dependent guards
    (Dropout etc.) that don't relate to the §1 audit fix.
    """
    from mergedna.nn.merge import LocalAllToAll

    merger = LocalAllToAll(window_size=8)
    compiled = torch.compile(merger, dynamic=True, backend="eager")
    x1 = torch.randn(2, 64, 16, device=device)
    x2 = torch.randn(2, 96, 16, device=device)
    sm1 = compiled(x1, r=8)
    sm2 = compiled(x2, r=8)
    assert sm1.shape == (2, 64 - 8, 64)
    assert sm2.shape == (2, 96 - 8, 96)
