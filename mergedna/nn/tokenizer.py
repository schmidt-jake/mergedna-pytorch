import torch


class Tokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = vocab

    def __call__(self, x: str) -> torch.Tensor:
        out = torch.empty(len(x), dtype=torch.long)
        for i, char in enumerate(x):
            if char not in self.vocab:
                raise ValueError(f"Character {char} is not in the vocabulary")
            out[i] = self.vocab.index(char)
        return out
