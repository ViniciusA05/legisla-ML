# Single entry point for the quality gates. CI calls these exact targets.
# Usage: `make check` before every push.

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF_VERSION := 0.17.4
RUFF         ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,uvx ruff==$(RUFF_VERSION))
PATHS  := src/ tests/ scripts/

.PHONY: check lint format-check format test invariants lint-language

check: lint format-check test invariants ## Everything CI runs

lint: ## Ruff linter
	$(RUFF) check --config pyproject.toml $(PATHS)

format-check: ## Ruff formatter (verify only)
	$(RUFF) format --check --config pyproject.toml $(PATHS)

format: ## Apply Ruff formatting
	$(RUFF) format --config pyproject.toml $(PATHS)

test: ## Unit tests with the >=85% coverage gate
	PYTHONPATH=. $(PYTHON) -m pytest tests/unit/ --cov=src --cov-fail-under=85 --cov-report=term-missing

invariants: ## Local-path / personal-name scan and SDD artifact completeness
	$(PYTHON) scripts/check_invariants.py

lint-language: ## LOCAL ONLY, advisory: heuristic non-English prose warnings (never in CI)
	$(PYTHON) scripts/lint_language.py
