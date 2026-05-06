from pathlib import Path

import pytest
import torch
from mergedna.model import MergeDNA
from mergedna.nn.attention import BlockLocalSelfAttention, MultiHeadSelfAttention, proportional_sdpa
from mergedna.nn.merge import Bipartite, LocalAllToAll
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
    """Load a FASTA file (single record), upper-case it, and tokenise A/C/G/T → 0/1/2/3."""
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
    """DTEM-style decoupled grouping projection dim d' << D (papers/DTEM_notes.md:104-113).

    DTEM uses 64 for ViT-S/B (D=384/768) and 128 for ViT-L (D=1024). For the small test
    config (D=64) we use 16, keeping the same ~D/4 ratio.
    """
    return max(16, d_model // 4)


def _build_model(d_model: int, num_heads: int) -> MergeDNA:
    return MergeDNA(
        embedder=torch.nn.Embedding(4, d_model),
        local_encoder=TransformerEncoder(
            TransformerEncoderLayer(
                # Local-window self-attention (paper's Local Encoder primitive,
                # papers/MergeDNA_notes.md:60). Wraps plain SDPA-based MHSA.
                attention=BlockLocalSelfAttention(
                    MultiHeadSelfAttention(
                        qkv_proj=torch.nn.Linear(d_model, d_model * 3),
                        num_heads=num_heads,
                        out_proj=torch.nn.Linear(d_model, d_model),
                    ),
                    window_size=_LOCAL_WINDOW_SIZE,
                ),
                token_merger=LocalAllToAll(
                    # Beta(5, 5) is centred at 0.5 with std ≈ 0.15; matches the paper's
                    # "L ∈ [0.4N, 0.6N]" sampling far better than uniform Beta(1, 1) and keeps
                    # output length stable enough to feed the latent encoder's Bipartite halving.
                    r_dist=torch.distributions.Beta(5.0, 5.0),
                    window_size=16,
                ),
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
                token_merger=Bipartite(),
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
                # Local Decoder mirrors Local Encoder's window structure (papers/MergeDNA_notes.md:88).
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

    # Train; track the moving-average loss. The 3-pass loss is stochastic (random merge counts in
    # `LocalAllToAll`, random AMTM mask) so the per-step value oscillates — we assert convergence
    # via a moving average rather than a single-step threshold.
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    max_steps, window, threshold = 1_500, 100, 0.15
    losses: list[float] = []
    best_avg = float("inf")
    for _ in range(max_steps):
        optimizer.zero_grad()
        loss = model.compute_loss(x)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if len(losses) >= window:
            best_avg = min(best_avg, sum(losses[-window:]) / window)
            if best_avg < threshold:
                return
    raise AssertionError(
        f"Failed to overfit batch: best {window}-step moving-average loss {best_avg:.4f} "
        f"not below {threshold} (initial loss {losses[0]:.4f}, final loss {losses[-1]:.4f})"
    )
