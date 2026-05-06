"""Shared fixtures for the mergedna test suite."""

from pathlib import Path

import pytest
import torch
from mergedna.nn.tokenizer import Tokenizer

_DEVICES: list[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=_DEVICES)
def device(request) -> torch.device:
    """A torch.device parametrized over CPU and (when available) CUDA."""
    return torch.device(request.param)


@pytest.fixture(autouse=True)
def _seed() -> None:
    """Seed every test for reproducibility."""
    torch.manual_seed(0)


@pytest.fixture
def autocast_dtypes(device: torch.device) -> list[torch.dtype]:
    """The mixed-precision dtypes worth exercising under autocast on the given device."""
    dtypes = [torch.bfloat16]
    if device.type == "cuda":
        dtypes.append(torch.float16)
    return dtypes


@pytest.fixture(scope="session")
def test_data_dir(pytestconfig: pytest.Config) -> Path:
    """Directory holding regenerable test fixtures (populated via `make test-data`)."""
    return pytestconfig.rootpath / "tests" / "data"


@pytest.fixture(scope="session")
def dna_tokens(test_data_dir: Path) -> torch.Tensor:
    """Tokenized DNA sequence loaded from `make test-data`'s output file.

    Skips the test if the file isn't present so the suite stays runnable on a fresh checkout.
    """
    path = test_data_dir / "hs1_chr1_sample.txt"
    if not path.exists():
        pytest.skip(f"Run `make test-data` to download the genome sample to {path}")
    return Tokenizer.dna().from_file(path)
