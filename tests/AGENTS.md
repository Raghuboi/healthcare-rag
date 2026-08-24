# Tests guide

Read root AGENTS first.

## Taxonomy

Every test lives in exactly one cohort directory under `tests/`:

| Directory | Purpose |
| --- | --- |
| `unit/<module>/` | fast isolated unit tests per module layer (domain, application, safety, generation, validation, retrieval, ingestion, evals-runner contracts) |
| `integration/` | real adapters + corpus + packaging + CLI/HTTP/MCP parity + process-boundary contracts; no network/model/Docker |
| `mutation/` | mutation probes proving the slimmed suite catches the five protected change classes |
| `support/` | shared non-test helpers (`corpus.py`, `fakes.py`, `paths.py`); never collected |

Top-level `tests/test_*.py` files hold the small deterministic architecture
detectors (AST-based import-time I/O and trust-boundary scans; helpers in
`tests/_import_audit.py`).

## Rules

- **No weakening**: assertions on dispositions, reason codes, evidence labels, or hard gates are never relaxed to make a suite pass.
- Support helpers import from `tests.support.*`; repo-root paths use `REPO_ROOT` from `tests/support/paths.py` (never `Path(__file__).parents[1]`).
- Typed recording fakes for the application ports live in `tests/support/fakes.py`; add one at a port when a test needs it.
- No live provider calls in the blocking suite; adapters are tested with recorded/duck-typed clients.
- Architecture detectors are AST-based, never source-text greps; each includes a temp-fixture violation test proving it fails when the boundary breaks.
- Import contracts are enforced by `uv run lint-imports` (`.importlinter`, part of `make lint`/`make check`); no broad ignore list.
- Natural-language phrase breadth lives in the reviewed eval datasets
  (`evals/behavior-dev.yaml`, `evals/cases.yaml`, holdouts), not in test
  tables: tests keep one representative per construction class plus every
  trust boundary (urgent precedence, exact citations, fail-closed errors,
  cancellation, content-safe failures).
- Coverage measures the full `src/healthcare_rag` tree with branch coverage
  and no source omissions; `fail_under` is a reported metric, not the gate.
