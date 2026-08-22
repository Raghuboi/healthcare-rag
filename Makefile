PYTHON ?= uv run python

.PHONY: sync format lint import-lint typecheck docstrings test eval eval-offline verify-baseline eval-accept benchmark-retrieval eval-compare chunking-experiment compare-chunks dense-index-build compare-retrievers compare-reranker compare-query-planning secret-scan package-smoke check audit

sync:
	uv sync --locked

format:
	uv run ruff format --check src/healthcare_rag tests evals scripts

import-lint:
	uv run lint-imports

lint: import-lint
	uv run ruff check src/healthcare_rag tests evals scripts

typecheck:
	uv run mypy src/healthcare_rag evals scripts

docstrings:
	uv run python scripts/check_docstrings.py

test:
	uv run pytest --cov --cov-branch --cov-report=term-missing

eval:
	uv run python -m evals.cli run --suite all --backend bm25 --output artifacts/evals/latest

eval-offline:
	uv run python -m evals.cli run --suite all --backend bm25 --output artifacts/evals/latest

verify-baseline:
	uv run python -m evals.cli verify-baseline

eval-accept:
	uv run python -m evals.cli eval-accept

benchmark-retrieval:
	uv run python scripts/benchmark_retrieval.py

eval-compare:
	uv run python -m evals.cli compare $(BASE) $(CANDIDATE)

chunking-experiment:
	uv run --group ingestion-docling python scripts/run_chunking_experiment.py --all --output artifacts/experiments/chunking

compare-chunks:
	uv run python -m evals.cli compare-chunks --experiments artifacts/experiments/chunking --output artifacts/evals/chunking-comparison

dense-index-build:
	uv run --group retrieval-dense healthcare-rag build-index --config configs/retrieval/minilm-l6-v2-rrf.yaml --output artifacts/experiments/retrieval/index

compare-retrievers:
	uv run --group retrieval-dense python -m evals.cli compare-retrievers --backends bm25,dense,rrf --suite retrieval --output artifacts/evals/retriever-comparison

compare-reranker:
	uv run --group retrieval-dense --group retrieval-rerank python -m evals.cli compare-reranker --baseline rrf --candidate cross-encoder-minilm-l6 --output artifacts/evals/reranking/cross-encoder-minilm-l6

compare-query-planning:
	uv run python -m evals.cli compare-query-planning --output artifacts/evals/query-planning

secret-scan:
	uv run python scripts/check_secrets.py

package-smoke:
	uv build --wheel --out-dir dist
	uv run python scripts/smoke_wheel.py dist/healthcare_rag-0.2.0-py3-none-any.whl

check: format lint typecheck docstrings test eval verify-baseline secret-scan package-smoke

audit:
	uv run pip-audit
