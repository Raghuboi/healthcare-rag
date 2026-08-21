---
name: benchmark-retrieval
description: Measure retrieval strategy changes with make eval report diffs and classify losses before proposing changes.
---

Measure retrieval strategy changes with `make eval` report diffs and classify
losses before proposing changes.

## Trigger

- "benchmark retrieval", "is dense/reranking worth it", "compare retrieval
  strategies", "why did ranking regress".

## Prerequisites

- Read `evals/AGENTS.md`; know the current baseline report
  (`evals/reports/latest/report.json`).

## Steps

1. Confirm the current baseline: run `make eval` on a clean tree and verify
  the tree stays clean (deterministic reports).
2. Implement or enable the candidate strategy on a branch (no live eval, no
  model downloads).
3. Re-run `make eval` and diff the JSON reports programmatically: routing
  accuracy, failure monotonicity, and per-case dispositions.
4. Classify every changed case: intended improvement, regression, label
  drift, or evidence-version drift. Record the classification in the plan.
5. Propose the measured change; do not edit gold labels after results and do
  not weaken a safety outcome to improve a retrieval metric.

## Output

A short comparison table in the plan/PR evidence: strategy, per-metric deltas,
case-level classification, recommendation.

## STOP conditions

- Any red safety case changes outcome; failure monotonicity regresses;
  evidence labels were tuned post-hoc.

## Never automatically

- Never run live/backend eval, model downloads, or optional adapters without
  explicit approval; never update accepted baselines silently.
