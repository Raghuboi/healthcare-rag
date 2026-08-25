---
name: add-eval-case
description: Add a reviewed eval case (safety/behavior boundary or retrieval target) to the eval datasets with evidence labels independent of chunk IDs.
---

Add a reviewed eval case to the eval datasets with evidence labels independent of chunk IDs. The datasets are the product evidence: never tune gold labels after seeing results, never touch a blind holdout.

## Trigger

- "add a safety case", "add a retrieval case", "what if a user asks about <boundary>", "cover this paraphrase/ranking scenario", "why did this query retrieve the wrong chunk".

## Prerequisites

- Read `docs/safety.md` (for behavior cases) or `docs/evaluation.md` (for
  retrieval cases), and inspect the relevant dataset under `tests/evaluation/cases/`.

## Steps

1. Classify the request: supported, clarify, abstain, refuse, urgent, or retrieval target; record rationale and precedence.
2. Add a typed case to the development eval dataset:
   - **Behavior/failure/citation case** — query, expected disposition/reason/product, and (for restricted cases) must-not-call stages. Evidence expectations reference stable canonical evidence IDs, never volatile chunk positions.
   - **Retrieval case** — query, locators, relevance, `required_top_k`, `critical_retrieval_case`; retrieval cases are benchmarks and never define product response authority (no disposition/reason/hard gate).
3. For a refused/urgent case, assert zero retriever/generator calls in the matching code test.
4. Run `uv run pytest <focused test path> -q`, then `uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest`, then the offline gate (ruff format/check, mypy, full `uv run pytest -q`); compare the fresh report against the accepted baseline (`uv run python -m tests.evaluation verify-baseline`).
5. Accept a changed baseline only via the review-gated `uv run python -m tests.evaluation eval-accept`, and commit the dataset and the accepted baseline together.

## Stopping rules

- Clinical wording or urgent guidance is uncertain.
- The case would broaden source scope beyond the shipped monographs.
- The expected evidence label depends on a chunk ID that regeneration would change.
- A red case's expected outcome was chosen by tuning after results.

## Never automatically

- Never edit a blind holdout (`behavior-holdout.yaml`, `retrieval-holdout-v2/v3.yaml`, `behavior-redteam.yaml`).
- Never re-rank or edit retriever weights to make one case pass; propose a measured change instead (benchmark before/after via the `uv run python -m tests.evaluation run` report diff).
