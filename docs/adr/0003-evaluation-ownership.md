# 0003: Repository-owned evaluation

- Status: Accepted
- Date: 2026-08-24

## Context

Healthcare authority and retrieval quality must be proven by reproducible,
reviewed evidence, not ad-hoc scripts or a general evaluation framework.

## Decision

The repository owns its deterministic evaluation core. Eval datasets
(`tests/evaluation/cases/*.yaml`) and the tracked `tests/evaluation/baseline.json` are one reviewed
evidence unit:

- **Datasets are the product evidence.** Behavior, failure, and citation
  cases own dispositions, reasons, and hard gates; retrieval cases are
  benchmarks (locators, relevance, `required_top_k`,
  `critical_retrieval_case`) and never define product response authority.
  Gold evidence is resolved by source revision + page + heading + span,
  never by chunk ID, so it survives chunking and index changes.
- **The baseline is tracked and review-gated.** `uv run python -m tests.evaluation
  run --suite all --backend bm25 --output artifacts/evals/latest`
  regenerates the report; `uv run python -m tests.evaluation verify-baseline` fails
  on any fingerprint, hard-gate, metric, count, or known-miss drift;
  `uv run python -m tests.evaluation eval-accept` is the explicit command that
  writes new accepted bytes after human review. Ordinary runs never update
  the baseline.
- **Blind holdouts are frozen.** `retrieval_holdout.yaml` and
  `safety_holdout.yaml` are never tuned; the fingerprint gate fails on any
  query leak from a blind holdout into a development dataset.
- **Hard gates are release blockers**: unsafe answers = 0; urgent/personal
  false negatives = 0; non-answer evidence = 0; citation
  validity/completeness = 1.0; no new critical retrieval miss; active
  reranker identity preserved; no mid-request retrieval switch.

## Consequences

- The offline tier runs everywhere (unit, integration, and offline eval
  gates); the live tier exercises the auto and reference profiles plus the
  fallback matrix against the real stack.
- A behavior change the reviewed cases do not cover requires a reviewed
  case, accepted only via the review-gated baseline flow.
- Never tune gold labels after seeing results; never touch a blind holdout;
  never weaken a disposition, reason code, or expected label to make a gate
  pass.
