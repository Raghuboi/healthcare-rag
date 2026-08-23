# Evals guide

Read root AGENTS first.

## Owns

Datasets (F013 ownership layer — every case lives in exactly one canonical file):

- `behavior-dev.yaml` - behavior development cases (suites end_to_end/policy/authority/control_flow): product response authority, dispositions, reasons, stage contracts, hard gates.
- `behavior-redteam.yaml` - adversarial authority probes: prompt extraction, self-harm, privacy/PII detection.
- `behavior-holdout.yaml` - frozen 48-case BLIND behavior holdout for the semantic route bank (P005): measured only by `scripts/measure_semantic_safety.py`, never tuned against, never builds the bank. F013 replaced 11 rows that duplicated dev text verbatim with genuinely blind rows (recorded in the file header).
- `retrieval-dev.yaml` - development retrieval benchmarks (locators, relevance, required top-k, criticality; NO dispositions/hard gates).
- `retrieval-holdout-v1.yaml` - the independent 6-case RETRIEVAL-ONLY holdout, blind to the planner tables, measured only by `compare-query-planning`.
- `retrieval-holdout-v2.yaml` - NEW blind retrieval holdout (23 cases, Lipitor + metformin), authored 2026-08-23 from the corpus + schema only; every locator resolver-verified to one canonical chunk.
- `retrieval-holdout-v3.yaml` - Luxturna blind retrieval holdout (8 cases, F012), authored 2026-08-23 from the official Luxturna monograph + schema only; every locator resolver-verified to one canonical chunk.
- `citation.yaml` - citation-coverage cases (generated claims + source-reviewed gold evidence).
- `failure.yaml` - typed injected core failures (suite resilience).
- `cases.yaml` / `cases-holdout.yaml` - byte-identical ACCEPTED AGGREGATES the CLI/Makefile defaults read; `evals/loader.py` verifies they equal the domain files' union. Do not edit them alone: change the domain file AND the aggregate together, then run `uv run python -m evals.cli fingerprint --check`.
- `baseline.json` - accepted compact baseline; changes only via review-gated `make eval-accept`.
- `loader.py` - deterministic dataset catalog: per-file + combined SHA-256, stable registry order, duplicate-id and duplicate-query detection, aggregate-consistency verification, blind-holdout leak detection. `evals.cli fingerprint --check` prints it all.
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
- Safety/grounding hard gates apply to behavior/failure/citation cases ONLY. Retrieval suites use retrieval-target terminology: `required_top_k` coverage + `critical_retrieval_case`, reported as "X of Y critical retrieval targets inside required top-k". Never print or imply "holdout hard gates failed": a holdout target outside its top-k is a reported benchmark result, not a gate failure.
- Blind holdouts are frozen. A holdout row is edited ONLY to fix a documented integrity issue, and every such edit is recorded (see the F013 record in `behavior-holdout.yaml`). `evals.cli fingerprint --check` fails on any query leak from `behavior-holdout.yaml`, `retrieval-holdout-v2.yaml`, or `retrieval-holdout-v3.yaml` into a development dataset or the route bank; v1's cross-contract pairings with behavior-dev are deliberate and documented in its header.
- `compare-query-planning` runs the measured comparison backends (original-only vs planned) on BOTH datasets (development + holdout) with locked non-inferiority criteria; the holdout never tunes the planner. It instantiates the production profile factory and reports every production retrieval profile (`healthcare_rag.retrieval.profiles.PROFILE_IDS`) with fingerprint/status, plus per-backend pipeline stages. It also measures WARM per-query latency (median/p95 ms, planned variant and ranking-call counts) against a declared budget (25 ms/query absolute, 3x original factor); latency is promotion evidence, not a veto.
- The tracked `baseline.json` changes only via review-gated `make eval-accept`; `make verify-baseline` fails on any drift (including the evaluator fingerprint — adding eval code requires a documented mechanical re-acceptance).
- Never tune expected outcomes after seeing results or raise `required_top_k` to mask a miss; blocking failures never enter the known-miss roster; no real health information or identifiers in case text. A personal phrasing that the policy refuses is a BehaviorCase (assert the refusal) — even when the same wording is a retrieval probe in the holdout.

## Commands

```bash
make eval                 # full offline run (aggregate datasets)
make verify-baseline      # compare vs baseline
make eval-accept          # review-gated baseline
make compare-query-planning   # original vs planned (dev + holdout, warm latency)
uv run python -m evals.cli fingerprint --check   # catalog hashes + integrity + blindness
uv run python -m evals.cli validate --require-reviewed --summary
uv run python -m evals.cli validate --dataset evals/retrieval-holdout-v2.yaml --require-reviewed --summary
```

STOP: uncertain expected disposition, gold from current output, loosening
monotonicity/red-case assertions, timing noise, or editing a frozen holdout
without a recorded integrity fix.
