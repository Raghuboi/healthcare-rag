---
name: run-quality-gates
description: Run focused tests first, then the canonical offline gate (and live tier when the stack is up), and record exit codes.
---

Run focused tests first, then the canonical offline gate, and record exit codes.

## Trigger

- "run the gates", "verify nothing broke", "is the tree green", before/after any code change.

## Prerequisites

- `uv sync --locked` already run (or run it). The live tier additionally needs the stack up (Weaviate + rebuilt index + host transport).

## Steps

1. Run focused tests for touched modules (e.g. `uv run pytest -q tests/unit/test_safety.py`).
2. Run the offline gate — `uv run ruff format --check healthcare_rag tests`, `uv run ruff check healthcare_rag tests`, `uv run mypy healthcare_rag`, full `uv run pytest -q`, `uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest`, `uv run python -m tests.evaluation verify-baseline`. Capture the exit codes.
3. When the stack is up, run the live tier: `docker compose up -d --wait`, `uv run healthcare-rag index --mode auto --reset`, then `WEAVIATE_LIVE_TESTS=1 uv run pytest -q tests/integration/test_weaviate_live.py tests/integration/test_resilience_live.py` (auto and reference profiles plus the fallback matrix). Capture the exit codes.
4. If anything fails, fix at root cause; never weaken a disposition, reason code, or expected eval label to make it pass.
5. When eval inputs changed, confirm the accepted baseline is still verified (`uv run python -m tests.evaluation verify-baseline`); accept a new baseline only through the review-gated `uv run python -m tests.evaluation eval-accept` (`tests/evaluation/baseline.json` is the only tracked eval artifact; reports regenerate under ignored `artifacts/evals/latest/`).
6. Record exit codes in the PR evidence block.

## Stopping rules

- A red safety eval case answers; failure monotonicity regresses; coverage drops below the configured floor; secret scan finds a leak.
- Any gate failure that would require weakening a safety assertion to fix.

## Never automatically

- Never run `uv run python -m tests.evaluation eval-accept` without a human review step.
- Never skip the live tier when the change touches retrieval, reranking, or fallback behavior.
