# Tests guide

Read root `AGENTS.md` first.

## Owns

The hermetic test suite under `tests/` (flat layout, e.g. `test_policy.py`,
`test_application.py`, `test_validation.py`, `test_cli.py`,
`test_ingestion.py`, `test_ingestion_cli.py`, `test_generators.py`,
`test_local_pipeline.py`, `test_composition.py`, `test_evals.py`,
`test_submission_docx.py`).

## Rules

- Tests are hermetic, synthetic, and offline: no real network, no API keys, no
  model downloads. Use recording fakes at application ports.
- Assert calls that must not happen (zero retriever/generator calls on refused
  or urgent paths).
- Critical safety/application/validation paths require full branch coverage;
  the aggregate gate is branch coverage with `fail_under = 85`.
- Typed failure injection (retrieval/generation) must demonstrate the failure
  can only reduce authority to abstention.
- Property-style checks (Hypothesis) are welcome where they strengthen
  normalization/span validation.
- Never put real health information or personal identifiers in test fixtures
  or assertions.
- `tests` is never imported by runtime code.

## Commands

```bash
uv run pytest tests -q
uv run pytest tests/test_policy.py -q
make check
```
