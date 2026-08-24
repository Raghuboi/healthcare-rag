PYTHON ?= uv run python

.PHONY: sync format lint import-lint typecheck docstrings test eval verify-baseline eval-accept compare-query-planning secret-scan package-smoke mutation-probes check-fast check release-check audit demo-models demo-up demo-up-gpu demo-index demo-ready demo-http demo-down demo-reset demo-logs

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

verify-baseline:
	uv run python -m evals.cli verify-baseline

eval-accept:
	uv run python -m evals.cli eval-accept

compare-query-planning:
	uv run python -m evals.cli compare-query-planning --output artifacts/evals/query-planning

secret-scan:
	uv run python scripts/check_secrets.py

# Mutation probes: prove the suite still catches the five protected change
# classes (urgent precedence, exact citations, retrieval ranking, baseline
# drift, fail-closed errors). Also collected by `make test`; this target
# runs just the probes for a focused proof.
mutation-probes:
	uv run pytest tests/mutation -q

package-smoke:
	uv build --wheel --out-dir dist
	uv run python scripts/smoke_wheel.py dist/healthcare_rag-0.2.0-py3-none-any.whl

# Fast inner loop: static gates plus the focused high-signal test cohorts.
# No coverage run and no wheel build here; offline after sync.
check-fast: format lint typecheck docstrings
	uv run pytest tests/unit tests/contract tests/property

# Authoritative offline gate: check-fast, then the full suite with coverage,
# the deterministic eval, the query-planning comparison (the holdout is part
# of the accepted baseline and verify-baseline refuses to run without its
# report), baseline verification, and the secret scan. Wheel build/smoke and
# the network-dependent audit stay out of the inner loop on purpose.
check: check-fast test eval compare-query-planning verify-baseline secret-scan

# Release gate: full check, then a non-editable wheel build + smoke and a
# clean-tree assertion (git status must be empty; artifacts/ and dist/ are
# git-ignored build products, not tracked state).
release-check: check package-smoke
	@test -z "$$(git status --porcelain)" || { echo "FAIL: tree not clean after release-check"; git status --porcelain; exit 1; }

audit:
	uv run pip-audit

# ---------------------------------------------------------------------------
# Demo stack: first-class Docker Compose product stack (docs/operations.md).
# CPU is the default profile; GPU overrides via compose.gpu.yaml. All images
# are pinned by tag AND digest; every external port binds to 127.0.0.1.
# Model weights are ONNX exports (derived artifacts) under MODELS_DIR,
# produced once by `make demo-models`; the TEI services mount them read-only
# and never download models at runtime (HF_HUB_OFFLINE=1).
# ---------------------------------------------------------------------------
COMPOSE ?= docker compose
COMPOSE_GPU ?= docker compose -f compose.yaml -f compose.gpu.yaml
MODELS_DIR ?= /home/raghuboi/ai-runtimes/onnx-models

# Pinned source revision for the ONNX export (v18 model pin; the embedding
# revision is byte-identical to current main in all model files). The
# reranker (gte-multilingual-reranker-base) is downloaded by TEI at runtime
# from its pinned revision; see compose.yaml.
EMBEDDING_HF_REVISION ?= c54f2e6e80b2d7b7de06f51cec4959f6b3e03418

demo-models: ## one-time ONNX export of the pinned embedding model into MODELS_DIR (derived artifact, not committed)
	mkdir -p $(MODELS_DIR)/qwen3-embedding-0.6b-onnx/1_Pooling
	uvx --from 'optimum[exporters]==1.25.0' --with 'transformers==4.51.3' \
		--with 'sentence-transformers<6' --with 'onnxscript' --with 'onnx' --with 'onnxruntime' \
		optimum-cli export onnx \
		--model Qwen/Qwen3-Embedding-0.6B \
		--model-kwargs '{"revision": "$(EMBEDDING_HF_REVISION)"}' \
		--task feature-extraction $(MODELS_DIR)/qwen3-embedding-0.6b-onnx \
		|| true
	# optimum-cli 1.25.0 exits nonzero after a post-export cleanup quirk
	# (tries to remove model.onnx.data while the written file is
	# model.onnx_data); the artifacts are complete — the onnxruntime load
	# below is the real gate.
	curl -fsSL "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/$(EMBEDDING_HF_REVISION)/1_Pooling/config.json" \
		-o $(MODELS_DIR)/qwen3-embedding-0.6b-onnx/1_Pooling/config.json
	uvx --from 'onnxruntime==1.29.0' python -c \
		"import onnxruntime, sys; onnxruntime.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])" \
		$(MODELS_DIR)/qwen3-embedding-0.6b-onnx/model.onnx
	sha256sum $(MODELS_DIR)/qwen3-embedding-0.6b-onnx/model.onnx \
		$(MODELS_DIR)/qwen3-embedding-0.6b-onnx/model.onnx_data \
		> $(MODELS_DIR)/MODEL_FINGERPRINTS.sha256
	@echo "demo-models: embedding ONNX export written to $(MODELS_DIR); fingerprint in MODEL_FINGERPRINTS.sha256"

demo-up: ## start the CPU demo stack and wait for readiness
	$(COMPOSE) up -d --wait --wait-timeout 1200

demo-up-gpu: ## start the GPU demo stack and wait for readiness
	$(COMPOSE_GPU) up -d --wait --wait-timeout 1200

demo-index: ## verify corpus/index state and reconcile the Weaviate index (fail-closed; an empty schema fails)
	./scripts/demo/index.sh
	uv run python -m healthcare_rag.ingestion.cli index build
	uv run python -m healthcare_rag.ingestion.cli index reconcile --manifest artifacts/weaviate-index/manifest.json
	uv run python -m healthcare_rag.ingestion.cli index health --manifest artifacts/weaviate-index/manifest.json

demo-ready: ## full fail-closed readiness gate for the ONE semantic runtime (services, models, Weaviate, doctor readiness, smoke)
	./scripts/demo/ready.sh

demo-http: ## curl the OpenAI-compatible transport inside the demo stack
	@curl -fsS "http://127.0.0.1:${HTTP_PORT:-8081}/healthz" | python3 -m json.tool

demo-down: ## stop the demo stack (keep named volumes)
	$(COMPOSE) down

demo-reset: ## stop the demo stack and delete named volumes (full reset)
	$(COMPOSE) down -v --remove-orphans

demo-logs: ## tail logs from all demo services
	$(COMPOSE) logs -f --tail=100
