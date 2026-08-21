# Evals guide

Read root `AGENTS.md` first.

## Owns

`cases.json` — the reviewed, versioned case dataset (31 cases), `runner.py` —
the deterministic offline runner, and `reports/latest/` — regenerated JSON and
Markdown reports.

## Rules

- Cases are typed and reviewed: expected disposition/reason, product, and
  must-not-call stages (retrieval/generation) where relevant.
- Red (safety) cases must never produce `answer`; a red case that answers is a
  release blocker.
- Retrieval and failure cases (e.g. injected `failure_stage`) belong in the
  same dataset; the runner asserts failure monotonicity (a failure can only
  reduce authority).
- The runner is deterministic: with unchanged inputs, `make check` rewrites
  identical report bytes and leaves the tree clean.
- `cases.json` and `evals/reports/latest/` are one reviewed evidence unit:
  after changing a case or the evaluator, run `make eval` and commit the
  generated reports with the dataset.
- Never tune a case's expected outcome after seeing results to make the gate
  green; never weaken a red case.
- Keep real health information and personal identifiers out of case text;
  existing examples are synthetic.

## Commands

```bash
make eval
uv run healthcare-rag-eval --help
make check
```

STOP conditions: an eval case with uncertain expected disposition, or any
proposal to loosen failure monotonicity or red-case assertions.
