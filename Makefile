.PHONY: help init dev tests test-data update clean

# Region of the human reference genome used by tests/model_test.py::test_overfit_batch.
# Genome `hs1` = T2T-CHM13 v2.0, the latest complete human assembly hosted by UCSC.
TEST_DATA_DIR := tests/data
TEST_GENOME_FA := $(TEST_DATA_DIR)/hs1_chr1_sample.fa
TEST_GENOME_GENOME := hs1
TEST_GENOME_CHROM := chr1
TEST_GENOME_START := 1000000
TEST_GENOME_END := 1010000

help:
	@echo "Targets:"
	@echo "  init      install uv (if missing), sync runtime deps"
	@echo "  dev       sync dev deps and install pre-commit hooks"
	@echo "  tests     run pytest"
	@echo "  test-data download a small DNA region from UCSC for tests"
	@echo "  update    refresh lockfile, deps, and pre-commit hook versions"
	@echo "  clean     remove caches and build artifacts"

init:
	command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync --no-dev

dev:
	uv sync
	uv run pre-commit install

tests:
	uv run pytest tests

test-data: $(TEST_GENOME_FA)

$(TEST_GENOME_FA):
	@mkdir -p $(TEST_DATA_DIR)
	@echo "Downloading $(TEST_GENOME_GENOME) $(TEST_GENOME_CHROM):$(TEST_GENOME_START)-$(TEST_GENOME_END) from UCSC..."
	@( echo '>$(TEST_GENOME_GENOME)|$(TEST_GENOME_CHROM):$(TEST_GENOME_START)-$(TEST_GENOME_END)'; \
	   curl -fsSL 'https://api.genome.ucsc.edu/getData/sequence?genome=$(TEST_GENOME_GENOME);chrom=$(TEST_GENOME_CHROM);start=$(TEST_GENOME_START);end=$(TEST_GENOME_END)' \
	     | sed -nE 's/.*"dna":[[:space:]]*"([A-Za-z]+)".*/\1/p' ) > $@
	@echo "Wrote $@ ($$(wc -c < $@) bytes)"

update:
	uv self update
	uv python upgrade
	uv sync -U
	uv run pre-commit autoupdate

clean:
	uv run ruff clean
	uv cache prune
	rm -rf .pytest_cache .ty_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
