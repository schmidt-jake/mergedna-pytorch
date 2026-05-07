# MergeDNA

A PyTorch implementation of [MergeDNA](https://arxiv.org/pdf/2511.14806), masked language model that learns to merge internal token representations for efficient processing.

## Getting started

1. `make init` installs the project dependencies
1. `make tests` runs the tests
1. `make test-data` downloads a small amount of real DNA data for running the E2E test
1. `uv run pytest tests -m slow -k test_overfit_batch` runs the E2E test that "proves" the implementation can "learn" (well, memorize) real DNA

## Design decisions

Not all design choices were spelled out in the paper, so this repo makes some intelligent guesses:

- NYI

## Extending ideas

- RoPE/ALiBi support
- autoregressive modeling (next token prediction) option (for e.g. sequence generation)
- Context parallelism (probably overkill since the whole point of the architecture is to reduce context length)
- restrict merges to adjacent tokens?
