# Tests guide

Read root `AGENTS.md` first.

## Taxonomy

Every test lives in exactly one cohort directory; no test files sit directly
under `tests/`. Cohorts:

| Directory | Purpose | Typical content |
| --- | --- | --- |
| `tests/unit/<module>/` | Fast, isolated unit tests for one module layer (`domain`, `application`, `safety`, `generation`, `validation`, `retrieval`, `ingestion`) | outcome contracts, policy decisions, rule tables, identity algorithms, typed-error taxonomy |
| `tests/property/` | Hypothesis invariants with bounded examples and no timing (`max_examples` bounded, `deadline=None`) | chunk identity determinism/material-change, `normalize_span` idempotence, restricted-phrase non-bypass, prompt evidence JSON roundtrip |
| `tests/contract/` | Interface/lifecycle contracts for ports, adapters, CLI process boundary | retriever adapter, generator adapters, dense/rerank/docling adapters, SDK fault translation, bootstrap lifecycle, CLI rendering/failure, index admin |
| `tests/integration/` | Real adapters + corpus + packaging, no network/model/Docker | local pipeline, corpus manifest/runtime, retrieval benchmark, chunking experiment, wheel build/packaging |
| `tests/evals/` | Offline eval-runner contracts | eval metrics/routing, dataset fail-closed, baseline verification, CLI exit codes |
| `tests/architecture/` | Executable architecture boundaries (AST + Import Linter) | provider-SDK confinement, no tests/evals imports, no `logging.basicConfig` outside CLI, no import-time I/O, no top-level data paths, wheel resource packaging, lint-imports gate |
| `tests/support/` | Shared non-test helpers (`corpus.py`, `fakes.py`, `paths.py`) | never collected; no `test_` prefix |

## Rules

- **No test disappears.** Moving or splitting a file must preserve every test
  function identity; only explicit renames/additions are allowed.
- **No weakening.** Assertions on dispositions, reason codes, evidence labels,
  or hard gates are never relaxed to make a suite pass.
- **Support helpers** import from `tests.support.*`; repository-root paths use
  `REPO_ROOT` from `tests/support/paths.py` (never `Path(__file__).parents[1]`).
- **Typed fakes** for the application ports (`Retriever`, `AnswerGenerator`,
  `ConversationStore`) live in `tests/support/fakes.py`; they record immutable
  call tuples and expose configurable typed defects. Reranker and
  dense-retrieval fakes do not exist yet — the `Reranker` port exists in
  `application/ports.py`, and the optional dense/rerank adapters are exercised
  through contract tests with injected duck-typed clients; add a typed
  recording fake at the port when a test needs one.
- **No live provider calls** in the blocking suite; provider adapters are
  tested with recorded/duck-typed clients.
- **Property tests** must target real invariants, keep `max_examples` bounded,
  and never assert on timing.
- **Architecture detectors** are AST-based, never source-text greps; each
  detector includes a deliberate temp-fixture violation test proving it fails
  when the boundary breaks.
- **Import contracts** are enforced by `uv run lint-imports` (`.importlinter`,
  part of `make lint`/`make check`); the contract set has no broad ignore list.
- **Coverage** measures the full `src/healthcare_rag` tree with branch
  coverage and no source omissions; `fail_under = 85`.
