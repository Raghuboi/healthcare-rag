---
name: add-safety-case
description: Add a reviewed healthcare boundary case to policy tests and the scenario eval dataset.
---

Add a reviewed healthcare boundary case to policy tests and the scenario eval dataset.

## Trigger

- "add a safety case", "what if a user asks about <boundary>",
  "cover this refusal/urgent/privacy scenario".

## Prerequisites

- Read `AGENTS.md`, `src/healthcare_rag/safety/AGENTS.md`, `tests/AGENTS.md`,
  `evals/AGENTS.md`, and `docs/adr/0001-product-boundary.md` +
  `docs/adr/0002-fail-closed-flow.md`.

## Steps

1. Classify the request: supported, clarify, abstain, refuse, urgent, or
   privacy-rule (identifying data); record rationale and precedence against
   neighboring rules.
2. Add a focused policy table test in `tests/unit/safety/test_policy.py` (and
   a precedence/collision test when multiple rules can match).
3. Add a typed scenario case to `evals/cases.yaml` with expected
   disposition/reason/product and must-not-call stages.
4. For a restricted (refused/urgent/privacy) case, assert zero
   retriever/generator calls.
5. Run `uv run pytest tests/unit/safety -q`, then `make eval`, then
   `make check`; accept a changed baseline only via `make eval-accept` after
   review.
6. Commit `evals/cases.yaml` together with the accepted baseline.

## STOP conditions

- Clinical wording or urgent guidance is uncertain;
- the case would broaden source scope beyond the bundled monographs;
- a red case's expected outcome was chosen by tuning after results.

## Never automatically

- Never weaken an existing disposition or reason code; never log matching
  query substrings; never change urgent wording without human review.
