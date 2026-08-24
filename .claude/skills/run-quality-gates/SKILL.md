---
name: run-quality-gates
description: Run focused tests first, then the canonical make check gate (and live gate when the stack is up), and record exit codes.
---

Run focused tests first, then the canonical `make check` gate, and record exit codes.

## Trigger

- "run the gates", "verify nothing broke", "is the tree green", before/after any code change.

## Prerequisites

- `uv sync --locked` already run (or run it). `make check-live` additionally needs the stack up (Weaviate + index + host transport).

## Steps

1. Run focused tests for touched modules (e.g. `uv run pytest tests/unit/safety -q`).
2. Run `make check` (format, lint, import contracts, type checks, docstrings, tests with branch coverage, offline eval, baseline verify, secret scan, mutation probes). Capture the exit code.
3. When the stack is up, run `make check-live` (reference profile + compatibility profile + fallback matrix). Capture the exit code.
4. If anything fails, fix at root cause; never weaken a disposition, reason code, or expected eval label to make it pass.
5. When eval inputs changed, confirm the accepted baseline is still verified (`make verify-baseline`); accept a new baseline only through the review-gated `make eval-accept` (`evals/baseline.json` is the only tracked eval artifact; reports regenerate under ignored `artifacts/evals/latest/`).
6. Record exit codes in the PR evidence block.

## Stopping rules

- A red safety eval case answers; failure monotonicity regresses; coverage drops below the configured floor; secret scan finds a leak.
- Any gate failure that would require weakening a safety assertion to fix.

## Never automatically

- Never run `make eval-accept` without a human review step.
- Never skip `make check-live` when the change touches retrieval, reranking, or fallback behavior.
