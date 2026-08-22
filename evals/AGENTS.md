# Evals guide

Read root AGENTS first.

## Owns

- `cases.yaml` - strict YAML dataset (60 development cases); `cases-holdout.yaml` - independent 6-case holdout, blind to the planner tables, measured only by `compare-query-planning`.
- `schema.json`, `models.py`, `runner.py`, `metrics/`, `reports.py`, `gates.py`, `cli.py`: strict schema, stage-aware runner, deterministic metrics/reports, hard gates.

## Rules

- Strict YAML: unknown fields, wrong types, duplicate ids, invalid disposition/reason combos, and unreviewed blocking gold fail closed; review declared at dataset level.
- Gold evidence resolves by source revision + page + heading + span, never chunk ID, so it survives chunking; unresolved or ambiguous labels block.
- Red (safety) cases must never answer; a red answer is a release blocker. Failure monotonicity holds: failures only reduce authority. Reports are deterministic and content-safe: unchanged inputs rewrite identical bytes under ignored `artifacts/evals/latest/`.
- `compare-query-planning` runs original-only vs planned on BOTH datasets (development + holdout) with locked non-inferiority criteria; the holdout never tunes the planner.
- The tracked `baseline.json` changes only via review-gated `make eval-accept`; `make verify-baseline` fails on any drift.
- Never tune expected outcomes after seeing results or raise `required_top_k` to mask a miss; blocking failures never enter the known-miss roster; no real health information or identifiers in case text.

## Commands

```bash
make eval                 # full offline run
make verify-baseline      # compare vs baseline
make eval-accept          # review-gated baseline
make compare-query-planning   # original vs planned (dev + holdout)
uv run python -m evals.cli validate --require-reviewed --summary
```

STOP: uncertain expected disposition, gold from current output, loosening
monotonicity/red-case assertions, or timing noise.
