---
name: rehearse-demo
description: Run the five-minute reviewer demo rehearsal against the live stack and record PASS/FAIL without fabricating answers.
---

Run the reviewer demo rehearsal against the live stack and record PASS/FAIL without fabricating answers.

## Trigger

- "rehearse the demo", "run the rehearsal", "is the demo ready", before recording the demo video.

## Prerequisites

- Stack up: `uv sync --locked`, `uv run healthcare-rag models prepare`, `docker compose up -d`, `uv run healthcare-rag index --mode auto --reset`, and `uv run healthcare-rag serve --host 127.0.0.1 --port 8102` running.
- Read `docs/operations.md` (protocol) and `tests/evaluation/cases/demo.yaml` (frozen manifest).

## Steps

1. Run the rehearsal: `uv run python tests/evaluation/rehearse.py --full`.
2. Verify the contract: `FAIL=0`, `SKIP=0`, under five minutes, no model download during the run, no secret visible in output.
3. The full rehearsal owns the healthy, baseline, provider, and chaos legs and restores services in `finally`.
4. The report lands in `artifacts/demo/` (git-ignored); never commit rehearsal outputs.
5. If anything FAILs, fix at root cause and re-run until the matrix is clean before any camera starts.
6. Never fabricate or omit a baseline answer: full mode requires the untouched template via the `demo/baseline-openai-adapter` branch and fails when it is unavailable.

## Stopping rules

- Any FAIL item; a skipped baseline leg during the recording session.
- The active reranker is not actually called in the reference profile (check `/healthz` reports the reranker backend and identity).
- Any secret, raw query, or raw evidence text appears in rehearsal output.

## Never automatically

- Never run the chaos items against a shared or production-like stack.
- Never weaken an expected disposition in `tests/evaluation/cases/demo.yaml` to make a FAIL pass.
