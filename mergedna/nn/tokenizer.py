"""Per-character tokenizer for nucleotide sequences."""

from pathlib import Path
from typing import Self

import torch


class Tokenizer:
    """Maps single-character symbols to integer ids.

    Built for DNA — `Tokenizer.dna()` is the standard A/C/G/T → 0/1/2/3 map. It upper-cases its
    input (so `a/c/g/t` are accepted as well) and silently drops ambiguity codes (N, R, Y, …).
    The general constructor accepts any vocabulary; pass `skip_unknown=False` to raise on
    out-of-vocab characters instead of dropping them, and `upper=True` to upper-case input
    before look-up.
    """

    def __init__(self, vocab: list[str], *, skip_unknown: bool = False, upper: bool = False) -> None:
        self.vocab = vocab
        self._index = {ch: i for i, ch in enumerate(vocab)}
        self.skip_unknown = skip_unknown
        self.upper = upper

    @classmethod
    def dna(cls) -> Self:
        """Standard DNA tokenizer: A=0, C=1, G=2, T=3.

        Upper-cases input so `a/c/g/t` are folded onto `A/C/G/T`; ambiguity codes (and any other
        out-of-vocab character) are dropped silently.
        """
        return cls(vocab=["A", "C", "G", "T"], skip_unknown=True, upper=True)

    def __call__(self, x: str) -> torch.Tensor:
        if self.upper:
            x = x.upper()
        if self.skip_unknown:
            ids = [self._index[ch] for ch in x if ch in self._index]
        else:
            try:
                ids = [self._index[ch] for ch in x]
            except KeyError as e:
                raise ValueError(f"character {e.args[0]!r} is not in vocabulary {self.vocab!r}") from e
        return torch.tensor(ids, dtype=torch.long)

    def from_file(self, path: Path | str) -> torch.Tensor:
        """Tokenize a plain-text file's contents.

        Reads the whole file, strips whitespace, and tokenizes. Suitable for the project's
        `make test-data` artifact (a single contiguous run of bases) and any similar file with
        no record headers.
        """
        text = "".join(Path(path).read_text().split())
        return self(text)
