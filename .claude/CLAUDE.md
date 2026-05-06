This repo is a production-quality pytorch implementation of the MergeDNA architecture.

The MergeDNA and related papers are in `papers/*.pdf`, with summaries (`papers/*_notes.md`).

## Coding style

- For custom `torch.nn.Module`s, prefer composition over inheritance. Pass submodules to `__init__`.
- Use `torch.Tensor.method()` instead of `torch.method()`. Example: use `x.log1p()`, not `torch.log1p(x)`.
- Write inline comments for tensor dimensions. Example: `(*B, S, D)`.

### Tensor dimension legend

|Symbol|Meaning|
|---|---|
|B|Batch|
|S|Sequence length (generic)|
|N|Unmerged sequence length|
|L|Merged sequence length|
|D|Embedding dimension|
|W|Window length|
|...|Arbitrary/optional dimension(s)|
|*B|One or more arbitrary (batch) dimensions|

## Testing

Generally, tests should:

- check numerical correctness (including BF16 AMP)
- check shape correctness
- check autograd correctness
- check torch.compile compatibility (no graph breaks)
- use pytest fixtures, `parametrize` decorators, and `subtests` where appropriate
- should run on CUDA GPU if available
