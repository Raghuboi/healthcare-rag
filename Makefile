PYTHON ?= uv run python

.PHONY: sync format lint import-lint typecheck docstrings ci-workflow test eval eval-offline benchmark-retrieval eval-compare chunking-experiment compare-chunks dense-index-build compare-retrievers compare-reranker secret-scan package-smoke docx check audit

sync:
	uv sync --locked

format:
	uv run ruff format --check src/healthcare_rag tests evals scripts

import-lint:
	uv run lint-imports

lint: import-lint
	uv run ruff check src/healthcare_rag tests evals scripts

typecheck:
	uv run mypy src/healthcare_rag evals

docstrings:
	uv run python scripts/check_docstrings.py

ci-workflow:
	uv run python scripts/lint_workflow.py .github/workflows/ci.yml

test:
	uv run pytest --cov --cov-branch --cov-report=term-missing

eval:
	uv run python -m evals.cli run --suite all --backend bm25 --output evals/reports/latest

eval-offline:
	uv run python -m evals.cli run --suite all --backend bm25 --output evals/reports/latest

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

secret-scan:
	uv run python scripts/check_secrets.py

package-smoke:
	uv build --wheel --out-dir dist
	uv run python scripts/smoke_wheel.py dist/healthcare_rag-0.2.0-py3-none-any.whl

docx:
	uv run python scripts/build_submission_docx.py docs/submission/technical-writeup.md docs/submission/technical-writeup.docx

check: format lint typecheck docstrings ci-workflow test eval secret-scan package-smoke

audit:
	uv run pip-audit
