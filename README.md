# MergeDNA

## To do

- download snippet of real DNA sequence (e.g. latest human reference genome assembly) for e2e test
- merge logic needs to support weighted average reduction (explicitly mentioned in MergeDNA paper), which means we need to track the count of source tokens in each merged token (which we need anyways for proportional attention (ToMe)). maybe we can get this for free by multiplying source matrices?

## Open questions

- is every attention op causal?
- what are the various loss terms?
- should loss terms be balanced more robustly?
- does the paper really do 3 forward passes end-to-end per step, or is it referring to the separate forwards of each submodule?
- is proportional_sdpa used for every attention op, or just in the latent encoder and decoder?
- is the loss next-token prediction or masked token prediction? the use of causal attention would imply the former...
- how are sequences handled when not a multiple of window_size? Padding?

## Extending ideas

- Context parallelism
- RoPE
- restrict merges to adjacent tokens?
