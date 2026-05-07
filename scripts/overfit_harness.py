"""Run a tighter version of test_overfit_batch and report convergence metrics.

Mirrors `tests/model_test.py::test_overfit_batch` but emits a structured result line
(`RESULT: steps=<N> final_acc=<A> milestones=<dict>`) instead of asserting. Intended for A/B
comparison across the six paper-vs-code divergences in `papers/findings.md`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from mergedna.loss import MergeDNALoss  # noqa: E402
from mergedna.nn.tokenizer import Tokenizer  # noqa: E402

from model_test import _build_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    dna_path = Path(__file__).resolve().parents[1] / "tests/data/hs1_chr1_sample.txt"
    dna_tokens = Tokenizer.dna().from_file(dna_path)

    batch_size, sequence_length = 8, 256
    d_model, num_heads = 64, 4
    model = _build_model(d_model, num_heads).to(device)
    needed = batch_size * sequence_length
    x = dna_tokens[:needed].view(batch_size, sequence_length).to(device)

    model.eval()
    with torch.inference_mode():
        preds = model(x)
        init_acc = (preds.argmax(-1) == x).float().mean().item()

    criterion = MergeDNALoss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    milestones = [100, 250, 500, 750, 1000, 1250, 1500]
    milestone_acc: dict[int, float] = {}
    steps_to_99 = -1
    final_acc = init_acc
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(x)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            preds = model(x)
            acc = (preds.argmax(-1) == x).float().mean().item()
        final_acc = acc

        if step in milestones:
            milestone_acc[step] = acc
            print(
                f"  step={step:4d}  acc={acc:.4f}  loss={loss.item():.4f}  elapsed={time.time() - t0:.1f}s", flush=True
            )

        if acc >= 0.99 and steps_to_99 < 0:
            steps_to_99 = step
            print(f"  HIT 99% at step={step}", flush=True)
            break

    elapsed = time.time() - t0
    print(
        "RESULT "
        + json.dumps(
            {
                "label": args.label,
                "steps_to_99": steps_to_99,
                "final_acc": final_acc,
                "init_acc": init_acc,
                "milestones": milestone_acc,
                "elapsed_s": round(elapsed, 1),
                "device": args.device,
                "max_steps": args.max_steps,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
