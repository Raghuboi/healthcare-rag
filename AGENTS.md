# Healthcare RAG contributor instructions

## Mission

This repository implements a deliberately narrow, fail-closed, monograph-grounded
healthcare information assistant. It answers factual, non-personalized questions
about the bundled Canadian Lipitor and metformin product monographs only when
deterministic policy and exact-span evidence validation support every material claim.

It does not diagnose, interpret an individual's symptoms or laboratory values,
recommend or personalize treatment, handle emergencies through RAG, or store
patient profiles. The repository is the durable deliverable: a future
contributor must find the product boundary, architecture, commands, tests,
evals, and decisions without reconstructing project history.

## Read this first

Read this file, `CONTEXT.md`, the accepted ADRs relevant to the task
(`docs/adr/`), every nearest nested `AGENTS.md` from the root to each target
path, and adjacent tests (`tests/`) and eval cases (`evals/cases.yaml`).

Nested files add local constraints; they do not override the healthcare or
evidence invariants below.

## Non-negotiable invariants

- Deterministic safety policy runs before retrieval or generation.
- Urgent/refusal paths must not call RAG dependencies (no retrieval, no generation).
- Retrieval, generation, parsing, citation, timeout, and cancellation failures
  can only reduce authority to `abstain`; they can never become answers.
- Final user-facing text is built from validated exact evidence quotations,
  never from untrusted model claim text.
- `answer` requires evidence; non-answer outcomes must not expose evidence.
- Raw health queries, answers, prompts, evidence text, identifiers, and secrets
  are not logged; logging is sanitized metadata only.
- The product retains no conversation state; no query or answer is persisted.
- Preserve the strict Pydantic trust boundaries and the stable
  disposition/reason-code vocabulary.
- Every safety change requires unit tests plus a reviewed `evals/cases.yaml` case.
- After changing eval cases or evaluator behavior, run `make eval`; verify the
  accepted baseline (`make verify-baseline`) and accept changes only through the
  explicit review-gated `make eval-accept`.
- Never weaken a safety outcome, disposition, reason code, or proof to make a gate green.

## Canonical commands

```bash
uv python install 3.12
uv sync --locked
make check             # authoritative offline gate: format, lint, mypy, docstrings,
                       # tests, eval, query-planning comparison (dev + holdout),
                       # baseline verify, secret scan, wheel smoke
make eval              # full offline suite -> ignored artifacts/evals/latest
make verify-baseline   # compare the fresh report against the accepted baseline
make compare-query-planning  # original-only vs planned ablation on the development
                       # retrieval suite AND the independent holdout (cases-holdout.yaml)
make eval-accept       # explicit, review-gated baseline update
make audit             # explicit network-dependent dependency vulnerability scan
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag-eval --help
uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json docs/lipitor.pdf /tmp/out.json --product lipitor
```

`make check` is authoritative and offline after dependency installation. It
requires no API key, Docker service, model download, or live database.
`make audit` is the only network-dependent gate and is run explicitly.

## Repository map

```text
domain/         pure types: strict models, products, requests, reasons, evidence,
                outcomes (AssistantOutcome union)
safety/         deterministic policy: decisions, rules, routing, messages,
                normalization, policy.py (SafetyPolicy)
generation/     untrusted output contracts + versioned prompt resources
validation/     trust transition: citations, normalization, rendering
application/    RagApplicationService + Protocol ports + typed error taxonomy
adapters/       LocalBM25Retriever (default); extractive generator (default),
                OpenAI (optional)
retrieval/      pure algorithms: index, BM25, fusion, query planning (bounded
                lexical expansion; original V0 + at most 3 variants, weighted
                RRF k=60)
ingestion/      corpus contracts, identity, manifest, migration, CLI
cli/            interactive.py (process boundary), index_admin.py (doctor)
settings.py     validated config; no import-time provider work
bootstrap.py    ApplicationRuntime composition root (owns lifecycle)
tests/          hermetic cohorts: {unit,property,contract,integration,evals,
                architecture,support}
evals/          cases.yaml (strict reviewed dataset), cases-holdout.yaml
                (independent 6-case retrieval holdout, measured only by
                compare-query-planning), baseline.json (compact accepted
                baseline incl. holdout summary), cli.py (healthcare-rag-eval)
docs/adr/       accepted decisions (0001-0008)
docs/evaluation.md   accepted retrieval profile and measured rejections
scripts/        check_docstrings.py, check_secrets.py, smoke_wheel.py
data, docs/*.pdf     bundled monograph corpus (packaged into the wheel)
```

All paths above are under `src/healthcare_rag/` unless shown otherwise.
Per-file ownership and exact symbols live in each package's `AGENTS.md`; read
the nearest one before editing.

Domain never imports application, adapters, CLI, provider SDKs, filesystem, or
environment. Application imports ports, not concrete adapters. `bootstrap.py`
is the only runtime module that knows all concrete adapters. Runtime code never
imports `tests` or `evals`.

## Python and tooling

- Python 3.12; `pyproject.toml` and `uv.lock` are the dependency source of truth.
- Ruff (configured in `pyproject.toml`) + strict mypy with the Pydantic plugin;
  Google-style docstrings on public modules/classes/functions.
- Pydantic parses settings, provider output, corpus records, eval data, and final
  outcomes; no broad `Any`, blanket ignores, global SDK clients, or import-time
  provider/filesystem work.

## Tests and evals

- Tests are hermetic, synthetic, and offline (branch coverage,
  `--cov-fail-under=85`). Never put real health information or personal
  identifiers in tests, fixtures, reports, or logs.
- Use typed recording fakes at application ports; assert calls that must not
  happen (zero retriever/generator calls on refused or urgent requests).
- Evals separate policy, routing, retrieval, evidence/citation, and failure
  stages; red (safety) cases must never produce `answer`.
- `evals/cases.yaml` + the tracked `evals/baseline.json` are one reviewed
  evidence unit: `make eval`, verify (`make verify-baseline`), accept only via
  the review-gated `make eval-accept`; unchanged inputs leave the tree clean.

## Completion checklist

1. Run the focused tests for the touched modules first.
2. Run `make check`; fix every failure at its root cause.
3. When eval evidence changed, run `make verify-baseline`; accept a new baseline
   only through the explicit review-gated `make eval-accept`.
4. Run `git status --short` and `git diff`; commit only in-scope changes.
5. Never claim a gate ran when only a source audit occurred; never claim a green
   result without the exit code.

## Destructive, heavy, and online commands

These require explicit maintainer approval:

- `make audit` (network dependency scan) — safe but online; run explicitly.
- Wheel builds, fresh-clone smoke tests, and any install outside the checkout.
- Corpus regeneration, destructive migrations, or deleting bundled data.
- Optional OpenAI generation runs (`GENERATOR=openai ...` with a real key).
- Any live/backend eval; optional runs never update accepted baselines automatically.

## Agent safety rules

- Never print or copy `.env`, tokens, secrets, raw health queries, or raw evidence
  content into logs, reports, commits, or screenshots.
- Never weaken a reason code, hard gate, or expected evidence label to pass a test.
- Never claim a command was run when only a source audit occurred.
- Never update an accepted baseline silently; a baseline change requires
  `make eval-accept` after human review.
