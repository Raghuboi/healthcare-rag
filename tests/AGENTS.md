# Tests guide

Read root AGENTS first.

## Taxonomy

Every test lives in exactly one cohort directory under `tests/`:

| Directory | Purpose |
| --- | --- |
| `unit/<module>/` | fast isolated unit tests per module layer (domain, application, safety, generation, validation, retrieval, ingestion) |
| `property/` | Hypothesis invariants, bounded `max_examples`, `deadline=None` |
| `contract/` | port/adapter/CLI process-boundary contracts |
| `integration/` | real adapters + corpus + packaging; no network/model/Docker |
| `evals/` | offline eval-runner contracts |
| `architecture/` | executable boundaries (AST detectors + Import Linter) |
| `support/` | shared non-test helpers (`corpus.py`, `fakes.py`, `paths.py`); never collected |

## Rules

- **No test disappears**: moving or splitting a file preserves every test function identity; only explicit renames/additions are allowed.
- **No weakening**: assertions on dispositions, reason codes, evidence labels, or hard gates are never relaxed to make a suite pass.
- Support helpers import from `tests.support.*`; repo-root paths use `REPO_ROOT` from `tests/support/paths.py` (never `Path(__file__).parents[1]`).
- Typed recording fakes for the application ports live in `tests/support/fakes.py`; add one at a port when a test needs it. The `Reranker` and `ConversationStore` ports were removed with their rejected experiments; dense-retrieval fakes do not exist.
- No live provider calls in the blocking suite; adapters are tested with recorded/duck-typed clients.
- Architecture detectors are AST-based, never source-text greps; each includes a temp-fixture violation test proving it fails when the boundary breaks.
- Import contracts are enforced by `uv run lint-imports` (`.importlinter`, part of `make lint`/`make check`); no broad ignore list.
- Coverage measures the full `src/healthcare_rag` tree with branch coverage and no source omissions; `fail_under = 85`.
