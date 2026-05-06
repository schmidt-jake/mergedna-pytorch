.PHONY: help init dev tests update clean

help:
	@echo "Targets:"
	@echo "  init    install uv (if missing), sync runtime deps"
	@echo "  dev     sync dev deps and install pre-commit hooks"
	@echo "  tests   run pytest"
	@echo "  update  refresh lockfile, deps, and pre-commit hook versions"
	@echo "  clean   remove caches and build artifacts"

init:
	command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync --no-dev

dev:
	uv sync
	uv run pre-commit install

tests:
	uv run pytest tests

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
