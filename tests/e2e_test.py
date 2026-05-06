from typing import cast

import torch


def test_overfit_batch(batch_size: int, sequence_length: int, max_steps: int = 1_000):
    model = cast(torch.nn.Module, ...)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randint(4, (batch_size, sequence_length), dtype=torch.int32)

    for _ in range(max_steps):
        optimizer.zero_grad()
        loss = cast(torch.Tensor, model(x))
        loss.backward()
        optimizer.step()

    if (loss >= torch.finfo(loss.dtype).eps).item():
        raise AssertionError(f"Failed to overfit batch: final loss {loss.item()} is not close to zero")
