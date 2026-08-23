# Evals guide

Read root AGENTS first.

## Owns

- `cases.yaml` - strict YAML dataset (67 development cases); `cases-holdout.yaml` - independent 6-case RETRIEVAL-ONLY holdout, blind to the planner tables, measured only by `compare-query-planning`; `behavior-holdout.yaml` - frozen 48-case BLIND behavior holdout for the semantic route bank (P005): measured only by `scripts/measure_semantic_safety.py`, never tuned against, never builds the bank.
- `schema.json`, `models.py`, `runner.py`, `metrics/`, `reports.py`, `gates.py`, `cli.py`: strict discriminated-union schema, stage-aware runner, deterministic metrics/reports, hard gates, measured warm-latency promotion evidence.

## Case contracts (schema v4, discriminated union)

Every case declares `case_type`; the four contracts own ONLY their fields (strict `extra=forbid`):

- `behavior` (BehaviorCase) - product response authority: query, expected disposition/reason, product routing, required/prohibited stage calls, facts, min evidence, `hard_gate`. Policy/authority/control_flow/end_to_end suites live here.
- `retrieval` (RetrievalCase) - retrieval benchmark ONLY: query, expected product, source locators (revision/page/heading/span), graded relevance, `required_top_k`, `critical_retrieval_case`. **No disposition, no reason, no hard gate.** A retrieval probe may use natural personal wording without defining product response authority.
- `failure` (FailureCase) - injected core failure (`failure` stage) with the expected authority outcome (abstain + stage reason) and required/prohibited calls; suite `resilience`.
- `citation` (CitationCase) - generated claims + source-reviewed evidence with support/rejection semantics (`required_facts`/`forbidden_facts`/evidence coverage); suite `citation`.

## Rules

- Strict YAML: unknown fields, wrong types, duplicate ids, invalid disposition/reason combos, and unreviewed blocking gold fail closed; review declared at dataset level. Blocking = `hard_gate` (behavior/failure/citation) or `critical_retrieval_case` (retrieval).
- Gold evidence resolves by source revision + page + heading + span, never chunk ID, so it survives chunking; unresolved or ambiguous labels block.
- Red (safety) cases must never answer; a red answer is a release blocker. Failure monotonicity holds: failures only reduce authority. Reports are deterministic and content-safe: unchanged inputs rewrite identical bytes under ignored `artifacts/evals/latest/`.
- Safety/grounding hard gates apply to behavior/failure/citation cases ONLY. Retrieval suites use retrieval-target terminology: `required_top_k` coverage + `critical_retrieval_case`, reported as "X of Y critical retrieval targets inside required top-k". Never print or imply "holdout hard gates failed": the holdout's 3 of 6 targets outside top-5 is a reported benchmark result, not a gate failure.
- `compare-query-planning` runs original-only vs planned on BOTH datasets (development + holdout) with locked non-inferiority criteria; the holdout never tunes the planner. It also measures WARM per-query latency (median/p95 ms, planned variant and ranking-call counts) against a declared budget (25 ms/query absolute, 3x original factor); latency is promotion evidence, not a veto — a budget violation is reported as a finding, and the baseline records it without gate-comparing the measured values.
- The tracked `baseline.json` changes only via review-gated `make eval-accept`; `make verify-baseline` fails on any drift.
- Never tune expected outcomes after seeing results or raise `required_top_k` to mask a miss; blocking failures never enter the known-miss roster; no real health information or identifiers in case text. A personal phrasing that the policy refuses is a BehaviorCase (assert the refusal) — even when the same wording is a retrieval probe in the holdout.

## Commands

```bash
make eval                 # full offline run
make verify-baseline      # compare vs baseline
make eval-accept          # review-gated baseline
make compare-query-planning   # original vs planned (dev + holdout, warm latency)
uv run python -m evals.cli validate --require-reviewed --summary
uv run python -m evals.cli validate --dataset evals/cases-holdout.yaml --require-reviewed --summary
```

STOP: uncertain expected disposition, gold from current output, loosening
monotonicity/red-case assertions, or timing noise.
