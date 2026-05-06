# MergeDNA

## To do

- download snippet of real DNA sequence (e.g. latest human reference genome assembly) for e2e test
- merge logic needs to support weighted average reduction (explicitly mentioned in MergeDNA paper), which means we need to track the count of source tokens in each merged token (which we need anyways for proportional attention (ToME)). maybe we can get this for free by multiplying source matrices?

## Extending ideas

- Context parallelism
- RoPE
- restrict merges to adjacent tokens?
