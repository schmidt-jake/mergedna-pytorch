"""Unit tests for `mergedna.nn.tokenizer`."""

import pytest
import torch
from mergedna.nn.tokenizer import Tokenizer


class TestTokenizerDNA:
    def test_basic_mapping(self):
        out = Tokenizer.dna()("ACGT")
        torch.testing.assert_close(out, torch.tensor([0, 1, 2, 3], dtype=torch.long))

    def test_upper_cases_lowercase_bases(self):
        upper = Tokenizer.dna()("ACGT")
        lower = Tokenizer.dna()("acgt")
        torch.testing.assert_close(lower, upper)

    def test_upper_cases_mixed_case(self):
        out = Tokenizer.dna()("aCgT")
        torch.testing.assert_close(out, torch.tensor([0, 1, 2, 3], dtype=torch.long))

    def test_drops_ambiguity_codes(self):
        # N is the most common ambiguity code; R/Y/etc. behave the same.
        out = Tokenizer.dna()("ACNGT")
        torch.testing.assert_close(out, torch.tensor([0, 1, 2, 3], dtype=torch.long))

    def test_empty_string(self):
        out = Tokenizer.dna()("")
        assert out.shape == (0,)
        assert out.dtype == torch.long


class TestTokenizerGeneric:
    def test_strict_raises_on_unknown(self):
        tok = Tokenizer(vocab=["A", "B"], skip_unknown=False)
        with pytest.raises(ValueError, match="not in vocabulary"):
            tok("AXB")

    def test_skip_unknown_drops_silently(self):
        tok = Tokenizer(vocab=["A", "B"], skip_unknown=True)
        out = tok("AXBX")
        torch.testing.assert_close(out, torch.tensor([0, 1], dtype=torch.long))

    def test_no_upper_by_default(self):
        # Without `upper=True`, lowercase 'a' is out-of-vocab.
        tok = Tokenizer(vocab=["A"], skip_unknown=False)
        with pytest.raises(ValueError, match="not in vocabulary"):
            tok("a")


class TestFromFile:
    def test_reads_and_tokenizes(self, tmp_path):
        path = tmp_path / "seq.txt"
        path.write_text("ACGT\nacgt\n")
        out = Tokenizer.dna().from_file(path)
        torch.testing.assert_close(out, torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long))

    def test_strips_whitespace(self, tmp_path):
        path = tmp_path / "seq.txt"
        path.write_text("  AC \n  GT  ")
        out = Tokenizer.dna().from_file(path)
        torch.testing.assert_close(out, torch.tensor([0, 1, 2, 3], dtype=torch.long))
