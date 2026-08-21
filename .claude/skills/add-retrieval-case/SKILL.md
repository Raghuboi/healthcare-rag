---
name: add-retrieval-case
description: Add a reviewed retrieval/evaluation case to evals/cases.json with evidence labels independent of chunk IDs.
---

Add a reviewed retrieval/evaluation case to `evals/cases.json` with evidence
labels independent of chunk IDs.

## Trigger

- "add a retrieval case", "why did this query retrieve the wrong chunk",
  "cover this paraphrase/ranking scenario".

## Prerequisites

- Read `evals/AGENTS.md` and `healthcare_rag/adapters/AGENTS.md`.

## Steps

1. Inspect the current case shape and expected evidence labels in
   `evals/cases.json` (labels reference stable evidence IDs from the canonical
   corpus, not volatile chunk positions).
2. Add a typed case: query, expected disposition, expected product, and
   evidence expectations that stay valid across chunk re-segmentation.
3. Run `make eval`; compare the new report against
   `evals/reports/latest/report.json` (routing accuracy, failure monotonicity).
4. Do not tune gold labels after seeing results.
5. Commit `evals/cases.json` together with the regenerated reports.

## STOP conditions

- The expected evidence label depends on a chunk ID that regeneration would
  change; the case would require weakening an existing expected label.

## Never automatically

- Never re-rank or edit the retriever weights to make one case pass; propose a
  measured change instead (benchmark before/after via `make eval` report diff).
