"""Shared fixtures for the mergedna test suite."""

import pytest
import torch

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
