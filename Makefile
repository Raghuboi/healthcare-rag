PYTHON ?= uv run python

.PHONY: sync format lint typecheck test eval check audit

sync:
	uv sync --locked --all-groups

format:
	uv run ruff format --check healthcare_rag tests evals scripts

lint:
	uv run ruff check healthcare_rag tests evals scripts

typecheck:
	uv run mypy healthcare_rag/domain healthcare_rag/safety healthcare_rag/application healthcare_rag/adapters healthcare_rag/ingestion healthcare_rag/composition.py healthcare_rag/cli/interactive.py evals

test:
	uv run pytest --cov --cov-branch --cov-report=term-missing

eval:
	uv run python -m evals.runner --dataset evals/cases.json --output-dir evals/reports/latest

check: format lint typecheck test eval

audit:
	uv run pip-audit
