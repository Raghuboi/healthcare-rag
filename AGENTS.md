# Healthcare RAG contributor instructions

## Mission

This repository implements a deliberately narrow, fail-closed, monograph-grounded
healthcare information assistant. It answers factual, non-personalized questions
about the bundled Canadian Lipitor and metformin product monographs only when
deterministic policy and exact-span evidence validation support every material claim.

It does not diagnose, interpret an individual's symptoms or laboratory values,
recommend or personalize treatment, handle emergencies through RAG, or store
patient profiles. The repository itself is a deliverable: a future human or AI
contributor must be able to find the product boundary, architecture, commands,
tests, evals, decisions, and stop conditions without reconstructing this project's
history.

## Read this first

Before planning or editing:

1. Read this file and `CONTEXT.md`.
2. Read the accepted ADRs relevant to the task (`docs/adr/`).
3. Read the active plan for the task (`plans/`, indexed by `plans/README.md`).
4. Locate and read every nearest nested `AGENTS.md` from the root to each target path.
5. Inspect adjacent tests (`tests/`) and eval cases (`evals/cases.json`).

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
- Conversation persistence remains disabled by default (`NoOpConversationStore`).
- Preserve the strict Pydantic trust boundaries and the stable
  disposition/reason-code vocabulary.
- Every safety change requires unit tests plus a reviewed `evals/cases.json` case.
- After changing eval cases or evaluator behavior, run `make eval` and commit the
  deterministic reports together with the dataset.
- Never weaken a safety outcome, disposition, reason code, or proof to make a gate green.

## Canonical commands

```bash
uv python install 3.12
uv sync --locked --all-groups
make check        # authoritative offline gate: format, lint, mypy, tests, eval, secret scan
make eval         # versioned safety/retrieval cases -> evals/reports/latest
make audit        # explicit network-dependent dependency vulnerability scan
make docx         # rebuild docs/submission/technical-writeup.docx from reviewed Markdown
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag-eval --help
uv run healthcare-rag-migrate-chunks data/chunks_lipitor.json docs/lipitor.pdf /tmp/out.json --product lipitor
```

`make check` is authoritative and offline after dependency installation. It
requires no API key, Docker service, model download, or live database.
`make audit` is the only network-dependent gate and is run explicitly.

## Repository map and dependency direction

```text
src/healthcare_rag/domain        strict.py: StrictModel
                                 products.py: Product
                                 requests.py: UserRequest
                                 reasons.py: Disposition, ReasonCode
                                 evidence.py: Evidence, Citation
                                 claims.py: GeneratedClaim/GeneratedAnswer (untrusted),
                                 SupportedClaim/SupportedAnswer (trusted)
                                 outcomes.py: Answered, ClarificationRequired, Abstained,
                                 Refused, UrgentRedirect, AssistantOutcome (discriminated
                                 union, the only public result type)
src/healthcare_rag/safety        policy.py: SafetyPolicy, PolicyDecision, URGENT_MESSAGE,
                                 REFUSAL_MESSAGE, PRIVACY_MESSAGE (deterministic, runs
                                 before dependencies)
src/healthcare_rag/application   service.py: RagApplicationService (one use case)
                                 ports.py: Retriever, AnswerGenerator, ConversationStore
                                 validation.py: normalize_span, support_answer, render_supported
                                 errors.py: content-free operational taxonomy with stable
                                 ReasonCode metadata (CorpusUnavailable, RetrievalUnavailable,
                                 GenerationUnavailable + GenerationTimedOut/GenerationRateLimited,
                                 ProviderAuthenticationError, ModelOutputInvalid, StoreUnavailable)
src/healthcare_rag/adapters      local_retriever.py: JsonMonographRetriever
                                 generators.py: ExtractiveAnswerGenerator, OpenAIAnswerGenerator
src/healthcare_rag/ingestion     schema.py: ChunkRecord, IndexFingerprint, make_chunk_id,
                                 convert_legacy_chunks; cli.py: migrate
src/healthcare_rag/cli           interactive.py: argparse CLI + interactive loop
src/healthcare_rag/settings.py    Settings + _corpus_path/default_eval_dataset (validated config,
                                 resource path resolution; no import-time provider work)
src/healthcare_rag/bootstrap.py   ApplicationRuntime (composition root; builds the graph once,
                                 owns and idempotently closes only clients it creates)
tests                        hermetic unit/contract/integration tests (flat, 11 files)
evals                        cases.json (31 reviewed cases), runner.py, reports/latest
docs/adr                     accepted decisions (0001-0003) and reopen triggers
docs/submission              evidence, technical writeup, video plan, cold-agent trial
plans                        executor plans; plans/README.md is the authoritative index
scripts                      build_submission_docx.py, check_secrets.py, smoke_wheel.py
data, docs/*.pdf             bundled monograph corpus (also packaged into the wheel)
```

Domain never imports application, adapters, CLI, provider SDKs, filesystem, or
environment. Application imports ports, not concrete adapters. `bootstrap.py`
is the only runtime module that knows all concrete adapters. Runtime code never
imports `tests` or `evals`.

## Python and tooling

- Python 3.12; `pyproject.toml` and `uv.lock` are the dependency source of truth
  (`requirements.txt` is a compatibility installer only).
- One formatter and linter: Ruff (rules E, F, I, B, UP, SIM, RUF; line length 100).
- One type checker: strict mypy with the Pydantic plugin.
- Pydantic parses settings, provider output, corpus records, eval data, and final
  serialized outcomes; internal deterministic logic may use frozen dataclasses,
  enums, or tuples when parsing is unnecessary.
- No broad `Any`, blanket ignores, global SDK clients, or import-time
  provider/filesystem work.
- Docstrings follow Google convention on public modules/classes/functions;
  comments explain intent, ordering, safety, failure, lifecycle, or trade-offs.
- No shared frontend/backend types, no compatibility shims, no type casts to
  silence errors.

## Tests and evals

- Ordinary tests are hermetic, synthetic, and offline. Never put real health
  information or personal identifiers in tests, fixtures, reports, or logs.
- Use typed recording fakes at application ports; assert calls that must not happen
  (e.g. zero retriever/generator calls on refused or urgent requests).
- Critical safety/application/validation paths require high branch coverage;
  the aggregate gate is `--cov-fail-under=85` with branch coverage.
- Adapter tests map provider behavior without real network calls.
- Evals separate policy, routing, retrieval, evidence/citation, and failure stages;
  red (safety) cases must never produce `answer`.
- `evals/cases.json` and `evals/reports/latest/` are one reviewed evidence unit:
  regenerate and commit them together; unchanged inputs leave the tree clean.

## Completion checklist

1. Run the focused tests for the touched modules first.
2. Run `make check`; fix every failure at its root cause.
3. When evidence files changed, rebuild/validate the DOCX with `make docx`.
4. Record exact commands and results in the plan file and `plans/README.md`.
5. Run `git status --short` and `git diff`; commit only in-scope changes.
6. Never claim a gate ran when only a source audit occurred; never claim a green
   result without the exit code.

## Destructive, heavy, and online commands

These require explicit operator approval:

- `make audit` (network dependency scan) — safe but online; run explicitly.
- Wheel builds, fresh-clone smoke tests, and any install outside the checkout.
- Corpus regeneration, destructive migrations, or deleting bundled data.
- Optional OpenAI generation runs (`GENERATOR=openai ...` with a real key).
- Any live/backend eval; optional runs never update accepted baselines automatically.

## Agent safety rules

- Never print or copy `.env`, tokens, secrets, raw health queries, or raw evidence
  content into plans, logs, reports, or screenshots.
- Never weaken a reason code, hard gate, or expected evidence label to pass a test.
- Never merge overlapping worktrees without an orchestrator conflict review.
- Never claim a command was run when only a source audit occurred.
- Never update the Google memo with a result until the evidence ledger points to a
  current artifact/SHA.
- Treat the handoff and subagent summaries as leads; current repository state wins.
