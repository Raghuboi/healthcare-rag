SHELL := /bin/bash

.PHONY: sync format format-fix lint import-lint typecheck test eval verify-baseline \
	compare-query-planning mutation-probes secret-scan package-smoke check-fast \
	check check-live release-check audit up down index serve

sync:
	uv sync --locked

format:
	uv run ruff format --check healthcare_rag tests evals demo

format-fix:
	uv run ruff format healthcare_rag tests evals demo
	uv run ruff check --fix healthcare_rag tests evals demo

import-lint:
	uv run lint-imports

lint: import-lint
	uv run ruff check healthcare_rag tests evals demo

typecheck:
	uv run mypy healthcare_rag evals

test:
	uv run pytest -q

eval:
	uv run healthcare-rag eval run --suite all --backend bm25 --output artifacts/evals/latest

compare-query-planning:
	uv run healthcare-rag eval compare-query-planning --output artifacts/evals/query-planning

verify-baseline:
	uv run healthcare-rag eval verify-baseline

mutation-probes:
	uv run pytest tests/mutation -q

secret-scan:
	@matches=$$(git grep -nIE \
		'(api[_-]?key|token|password|secret)[[:space:]]*[:=][[:space:]]*[^[:space:]#]{16,}' \
		-- 'healthcare_rag/**' 'evals/**' 'docker-compose.yml' '.env.example' || true); \
	if [[ -n "$$matches" ]]; then \
		printf '%s\n' "$$matches"; echo 'FAIL: credential-like value found'; exit 1; \
	else echo 'secret scan: clean'; fi

package-smoke:
	uv build --wheel --out-dir dist
	uv run --isolated --no-project \
		--with dist/healthcare_rag-0.2.0-py3-none-any.whl healthcare-rag --help

check-fast: format lint typecheck
	uv run pytest tests/unit tests/test_trust_boundaries.py tests/test_no_import_time_io.py -q

check: check-fast test eval compare-query-planning verify-baseline mutation-probes secret-scan

up:
	docker compose up -d --wait

down:
	docker compose down --remove-orphans

index:
	uv run healthcare-rag index --mode auto --reset

serve:
	uv run healthcare-rag serve --host 127.0.0.1 --port 8102

check-live: up
	uv run healthcare-rag index --mode auto --reset --format json
	WEAVIATE_LIVE_TESTS=1 uv run pytest -q \
		tests/integration/test_weaviate_live.py \
		tests/integration/test_resilience_live.py
	@mkdir -p artifacts/demo; \
		uv run healthcare-rag serve --host 127.0.0.1 --port 8102 > artifacts/demo/server.log 2>&1 & pid=$$!; \
		trap 'kill $$pid 2>/dev/null || true; wait $$pid 2>/dev/null || true' EXIT; \
		ready=0; for _ in $$(seq 1 40); do \
			if curl -fsS http://127.0.0.1:8102/healthz >/dev/null; then ready=1; break; fi; \
			sleep 0.25; \
		done; \
		test $$ready -eq 1; \
		uv run python demo/rehearse.py --cli-parity

release-check: check package-smoke check-live
	@test -z "$$(git status --porcelain)" || { git status --porcelain; exit 1; }

audit:
	uv run pip-audit
