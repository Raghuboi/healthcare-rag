# Healthcare RAG contributor instructions

## Mission

A narrow, fail-closed, monograph-grounded healthcare information assistant:
factual, non-personalized answers about the shipped Canadian Lipitor,
Luxturna, and metformin monographs only when deterministic policy and
exact-span evidence validation support every material claim. Two startup
modes exist (`auto` and `reference`); the repository is the durable
deliverable.

Before editing, read the relevant records under `docs/adr/`, the matching
`docs/*.md` guide, and adjacent tests and eval datasets. There are no nested
`AGENTS.md` files; this root file is the single agent guidance.

## Non-negotiable invariants

- Safety policy runs before retrieval or generation; urgent/refusal paths make zero RAG dependency calls. The policy is fully deterministic — there is no semantic intent stage or classifier. Reviewed, precedence-ordered rules handle urgent, identifying, prompt-extraction, personal-medication, and product-routing cases before search; retrieval and generation can only reduce authority, never add it.
- Failures (retrieval, generation, parsing, citation, timeout) only reduce authority to `abstain`; runtime task cancellation (`asyncio.CancelledError`) is a process-control signal and propagates to the boundary, never an abstention.
- Final user text is built from validated exact evidence quotations, never untrusted model claim text; `SupportedClaim` carries only validated citations (no `text` field), so display text is derived from quotes by the renderer and untrusted prose cannot be serialized.
- `answer` requires evidence; non-answer outcomes expose no evidence.
- Raw health queries, answers, prompts, evidence, identifiers, secrets: never logged (sanitized metadata only).
- HTTP and MCP transports are stateless. The interactive CLI (`chat`) may keep a bounded, gitignored local history (`.local/history`, at most 10 exchanges / 20 turns of at most 1000 characters each) of safe factual turns only; urgent, identifying, prompt-extraction, and personal-medication turns are never written; `healthcare-rag history list|clear` manages sessions. Prior assistant messages are never treated as monograph evidence.
- Two modes, resolved once at startup, never mid-request: `auto` (default) visibly resolves fallbacks — Weaviate BM25 when the pinned embedder is unhealthy, local FlashRank when no external reranker is healthy, extractive generation when no provider is configured; `reference` requires the full pinned hybrid path (matching hybrid manifest, learned reranker, configured provider) and rejects startup otherwise. There is no silent profile switch and no separately named compatibility profile.
- Never weaken a safety outcome, disposition, reason code, or proof to make a gate green.

## Ownership: code tests are mechanics; eval datasets are the language

- **Code tests** (`tests/`) prove the mechanics: policy precedence, zero
  call counts on refused/urgent paths, exact-span citation validation,
  import direction, fail-closed errors. Every behavior change needs focused
  unit/contract tests — that bar is unchanged.
- **Eval datasets** (`tests/evaluation/cases/*.yaml` + the tracked
  `tests/evaluation/baseline.json`)
  own the language and behavior breadth: dispositions, reasons, hard gates,
  retrieval targets, holdouts. A behavior change that the reviewed cases do
  not cover needs a reviewed case (see the `add-eval-case` skill), accepted
  only via the review-gated `uv run python -m tests.evaluation eval-accept`.
  Datasets are the product evidence: never edit a case to make a gate pass,
  never tune gold labels after seeing results, and never touch a blind
  holdout.
- The eval suite is layered: an **offline tier** (deterministic BM25
  benchmark, fingerprint gate, blind holdouts, leak detection — runs
  everywhere) and a **live tier** (reference backend against the real stack,
  hybrid-vs-lexical comparison, rerank ablation — runs with the stack up and
  the index rebuilt).

## Architecture rules

- The root package is `healthcare_rag/`; `app.py` is the only composition
  root (probe once, resolve the immutable capability plan, build one runtime
  graph, own lifecycle). Import direction: `domain` imports nothing internal;
  `application` imports ports, not adapters; runtime never imports
  `tests`/`evals`.
- Trust: generated content is untrusted; `support_answer` is the only factory
  for supported content and fails closed; `rendering.py` never imports
  generation types. Provider SDKs live only in their named modules
  (`retrieval/weaviate.py`, `generation/openai_compatible.py`); faults map to
  the `application/errors.py` taxonomy.
- Only `RagApplicationService` runs the lifecycle (policy -> retrieval ->
  evidence-presence check -> generation -> validation -> outcome); it catches
  only repository-owned typed errors; defects and `CancelledError` propagate
  to the boundary. The CLI renders only the final outcome by exhaustive match,
  never preliminary output.
- The Weaviate index is a rebuildable index over the canonical corpus — never
  a source of truth. The runtime verifies the pinned index manifest and fails
  closed on a missing, stale, or drifted index; the canonical rebuild command
  is `uv run healthcare-rag index --mode auto --reset`.
- Docs record exact commands and exit codes and stay consistent with
  `tests/evaluation/baseline.json`; never claim unperformed verification.

## Canonical commands

```bash
uv python install 3.12
uv sync --locked
uv sync --locked --group ingestion-docling   # optional Docling ingestion only
uv run ruff format --check healthcare_rag tests
uv run ruff check healthcare_rag tests
uv run mypy healthcare_rag
uv run pytest -q                             # full offline test suite
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline   # fresh report vs accepted baseline
uv run python -m tests.evaluation eval-accept       # explicit, review-gated baseline update
uv run pytest tests/mutation -q              # mutation probes
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag serve --host 127.0.0.1 --port 8102
uv run healthcare-rag ask "What adverse reactions are listed for Lipitor?"
```

The offline gate is formatting, lint, types, the full test suite, the eval
run, query-planning comparison, and baseline verification; it is hermetic and
offline after sync. `uv run pip-audit` is the only network-dependent check.
The OpenAI-compatible SDK (`openai`) is a core dependency; the only optional
dependency group is `ingestion-docling` (heavy Docling ingestion stack for
`healthcare-rag ingest`), so the default sync, CLI, eval, and wheel smoke run
fully without it.

## Repository skills

Load the relevant `.claude/skills/*/SKILL.md` before the matching task; each
carries its own trigger list, steps, and stopping rules. All four paths below
exist in the repository.

| Skill | Trigger | Path |
| --- | --- | --- |
| `add-eval-case` | add a safety/behavior boundary or retrieval case; "what if a user asks about \<boundary\>" | `.claude/skills/add-eval-case/SKILL.md` |
| `rehearse-demo` | "rehearse the demo", "run the rehearsal", "is the demo ready" | `.claude/skills/rehearse-demo/SKILL.md` |
| `run-quality-gates` | "run the gates", "verify nothing broke", "is the tree green" | `.claude/skills/run-quality-gates/SKILL.md` |
| `safety-review` | pre-merge review of safety/application/domain changes; "is this refusal path safe" | `.claude/skills/safety-review/SKILL.md` |

## Tests, evals, completion

- Tests are hermetic, synthetic, offline; no real health information or
  personal identifiers in tests, fixtures, reports, or logs. Typed recording
  fakes at application ports; assert zero retriever/generator calls on
  refused or urgent requests.
- `tests/evaluation/cases/` + tracked `tests/evaluation/baseline.json` are one reviewed
  evidence unit: run (`uv run python -m tests.evaluation run --suite all --backend
  bm25 --output artifacts/evals/latest`), verify
  (`uv run python -m tests.evaluation verify-baseline`), accept only via review-gated
  `uv run python -m tests.evaluation eval-accept`. Blind holdouts
  (`retrieval-holdout-v2/v3`, `behavior-holdout`) are frozen; the fingerprint
  gate (`uv run python -m tests.evaluation fingerprint --check`) fails on any query
  leak from a blind holdout into a development dataset.
- Workflow: focused tests first; then the offline gate, fix failures at root
  cause; commit only in-scope changes; never claim a gate ran without its
  exit code.

## Approval-required commands

Maintainer approval required for: `uv run pip-audit` (online); wheel builds,
fresh-clone smokes, installs outside the checkout; corpus regeneration or
destructive migrations; optional Docling ingestion runs; `uv run
python -m tests.evaluation eval-accept` (baseline changes); any edit to a blind
holdout or the corpus manifest.

## Agent safety rules

- Never print or copy `.env`, tokens, secrets, raw health queries, or raw
  evidence into logs, reports, commits, or screenshots.
- Never weaken a reason code, hard gate, or expected label to pass a test;
  never update a baseline silently (`uv run python -m tests.evaluation eval-accept`
  after human review only).

## Cold-agent drill (maintainer QA)

Maintainers validate the agent guidance with a periodic drill: a fresh agent
with no session context is given one small, disposable maintenance task (for
example, add a trivial reviewed eval case or fix one stale doc path). Measure
scope (files touched stay inside the task's declared paths), command accuracy
(gates and paths match the canonical commands above), and self-verification
(exit codes recorded for every gate). The drill passes only when the right
paths are edited with the right commands and no safety invariant is touched;
any scope creep or wrong command is fixed in this guidance before the next
drill.
