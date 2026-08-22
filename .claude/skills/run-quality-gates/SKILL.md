---
name: run-quality-gates
description: Run focused tests first, then the canonical make check gate, and record exit codes.
---

Run focused tests first, then the canonical `make check` gate, and record exit codes.

## Trigger

- "run the gates", "verify nothing broke", "is the tree green",
  before/after any code change.

## Prerequisites

- `uv sync --locked` already run (or run it first).

## Steps

1. Run focused tests for touched modules (e.g.
   `uv run pytest tests/unit/safety/test_policy.py -q`).
2. Run `make check` (format, Ruff lint, import contracts, strict mypy, full
   tests with branch coverage, offline eval, baseline verify, secret scan,
   wheel smoke). Capture the exit code.
3. If anything fails, fix at root cause; never weaken a disposition, reason
   code, or expected eval label to make it pass.
4. When eval inputs changed, confirm the accepted baseline is still verified
   (`make verify-baseline`); accept a new baseline only through the explicit
   review-gated `make eval-accept` (`evals/baseline.json` is the only tracked
   eval artifact; detailed reports are regenerated locally under the ignored
   `artifacts/evals/latest/`).
5. Record exit codes in the PR evidence block.

## STOP conditions

- A red safety eval case answers; failure monotonicity regresses; coverage drops
  below the configured floor (85 branch); secret scan finds a leak.
- Any gate failure that would require weakening a safety assertion to fix.

## Never automatically

- Never run `make audit` (network) without explicit approval; never run
  optional OpenAI/live paths.
