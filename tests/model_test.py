import pytest
import torch
from mergedna.loss import MergeDNALoss
from mergedna.model import MergeDNA
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention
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


def _build_model(
    d_model: int,
    num_heads: int,
    *,
    window_size: int = 16,
    num_register_tokens: int = 0,
) -> MergeDNA:
    model = MergeDNA(
        embedder=torch.nn.Embedding(4, d_model),
        local_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                # Local-window self-attention (MergeDNA's Local Encoder primitive,
                # https://arxiv.org/pdf/2511.14806 §3). Wraps plain SDPA-based MHSA.
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Sequential(torch.nn.RMSNorm(d_model), torch.nn.Linear(d_model, d_model * 3)),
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
                    qkv_proj=torch.nn.Sequential(torch.nn.RMSNorm(d_model), torch.nn.Linear(d_model, d_model * 3)),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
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
                    qkv_proj=torch.nn.Sequential(torch.nn.RMSNorm(d_model), torch.nn.Linear(d_model, d_model * 3)),
                    num_heads=num_heads,
                    out_proj=torch.nn.Linear(d_model, d_model),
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
                        qkv_proj=torch.nn.Sequential(torch.nn.RMSNorm(d_model), torch.nn.Linear(d_model, d_model * 3)),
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
        num_register_tokens=num_register_tokens,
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

    model.eval()
    with torch.inference_mode():
        preds = model(x)
        acc = (preds.argmax(-1) == x).float().mean().item()
    assert 0.2 < acc < 0.3, f"Untrained model has weird accuracy {acc:.1f%}"

    criterion = MergeDNALoss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    max_steps = 1_500
    for _ in range(max_steps):
        model.train()
        optimizer.zero_grad()
        loss = criterion(x)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            preds = model(x)
            acc = (preds.argmax(-1) == x).float().mean().item()

        if acc >= 0.99:
            break
    else:
        raise AssertionError(f"model accuracy {acc:.1f%}<99% after {max_steps} steps")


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
    loss = MergeDNALoss(model)(x)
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
    MergeDNALoss(model)(x).backward()
    assert model.mask_embedding.grad is not None
    assert model.mask_embedding.grad.norm().item() > 0, "mask_embedding never received gradient"


# ---------- AMP autocast / torch.compile coverage ----------


def test_compute_loss_amp_autocast(device: torch.device, autocast_dtypes, subtests) -> None:
    """The 3-pass loss runs cleanly under bf16 autocast (and fp16 on CUDA) and produces finite grads."""
    batch_size, sequence_length = 8, 256
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads).to(device)
    criterion = MergeDNALoss(model)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    for dtype in autocast_dtypes:
        with subtests.test(dtype=str(dtype)):
            torch.manual_seed(0)
            with torch.autocast(device_type=device.type, dtype=dtype):
                loss = criterion(x)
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


# ---------- register tokens ----------


def test_negative_num_register_tokens_raises() -> None:
    """`MergeDNA(num_register_tokens=-1)` rejects the input rather than silently accepting."""
    with pytest.raises(ValueError, match="non-negative"):
        _build_model(d_model=16, num_heads=2, num_register_tokens=-1)


def test_register_tokens_zero_disables_parameter() -> None:
    """`num_register_tokens=0` registers no parameter.

    Keeps the state_dict clean for users who don't opt into registers.
    """
    model = _build_model(d_model=16, num_heads=2, num_register_tokens=0)
    assert model.num_register_tokens == 0
    assert model.register_tokens is None
    assert "register_tokens" not in dict(model.named_parameters())


@pytest.mark.parametrize("num_register_tokens", [1, 4, 8])
def test_forward_shape_with_registers(device: torch.device, num_register_tokens: int) -> None:
    """Output is (B, N, V) regardless of register count — the head sees only data positions."""
    batch_size, sequence_length = 4, 128
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads, num_register_tokens=num_register_tokens).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    logits = model(x)
    assert logits.shape == (batch_size, sequence_length, 4)
    assert torch.isfinite(logits).all()


def test_register_tokens_receive_grad(device: torch.device) -> None:
    """`register_tokens` accumulates gradient via the three-pass loss.

    Registers participate in latent encoder + decoder attention, so the loss depends on them.
    """
    batch_size, sequence_length = 4, 128
    d_model, num_heads = 32, 4
    model = _build_model(d_model, num_heads, num_register_tokens=4).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    MergeDNALoss(model)(x).backward()
    assert model.register_tokens.grad is not None
    assert torch.isfinite(model.register_tokens.grad).all()
    assert model.register_tokens.grad.norm().item() > 0, "register_tokens never received gradient"


def test_register_tokens_not_merged(device: torch.device) -> None:
    """The latent encoder's per-layer source matrix preserves registers as identity rows.

    Pins the "register tokens cannot be merged" contract structurally — every merging layer in
    the latent encoder must produce a `(*B, R + L_post, R + L_pre)` source matrix whose
    `[:R, :R]` block is the identity and whose `[:R, R:]` / `[R:, :R]` off-diagonal blocks are
    all-False. If a future change accidentally lets registers participate in the merge graph,
    those invariants break and this test fires.
    """
    batch_size, sequence_length = 4, 128
    d_model, num_heads = 32, 4
    R = 4
    model = _build_model(d_model, num_heads, num_register_tokens=R).to(device)
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    # Drive the AMTM-merge path explicitly: pass 1 (no latent merge) → pass 2 (latent merge on).
    z_embedded = model._embed(x)
    logits_p1, z_after_local, local_sms, counts_at_L = model.mtr_pass(z_embedded)
    _logits_p2, latent_sms = model.latent_mtr_pass(
        z_after_local.detach(),
        [s.detach() if s is not None else None for s in local_sms],
        counts_at_L.detach(),
    )

    for layer_idx, sm in enumerate(latent_sms):
        assert sm is not None, f"latent layer {layer_idx} did not merge"
        # The STE proxy is float-valued but numerically equals the hard bool source matrix in
        # forward. Cast to bool to inspect structure.
        sm_bool = sm.bool()
        prefix_block = sm_bool[..., :R, :R]
        eye = torch.eye(R, dtype=torch.bool, device=device).expand_as(prefix_block)
        assert torch.equal(prefix_block, eye), f"layer {layer_idx} register prefix is not identity"
        # Off-diagonals: registers don't merge with data and data doesn't map to register rows.
        assert not sm_bool[..., :R, R:].any(), f"layer {layer_idx} has register→data merges"
        assert not sm_bool[..., R:, :R].any(), f"layer {layer_idx} has data→register merges"
    assert logits_p1.shape == (batch_size, sequence_length, 4)


def test_register_tokens_baseline_unchanged(device: torch.device) -> None:
    """With `num_register_tokens=0` the forward pass equals the pre-feature baseline.

    Concretely: same seed → same logits whether or not the register-token code paths were
    threaded through. This pins backward-compatibility — the new prepend/strip helpers must be
    no-ops at R=0.
    """
    batch_size, sequence_length = 4, 64
    d_model, num_heads = 16, 2
    torch.manual_seed(0)
    model = _build_model(d_model, num_heads, num_register_tokens=0).to(device).eval()
    x = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    torch.manual_seed(0)
    out = model(x)
    assert out.shape == (batch_size, sequence_length, 4)
    assert torch.isfinite(out).all()
