# Healthcare RAG contributor instructions

## Mission

A narrow, fail-closed, monograph-grounded healthcare information assistant:
factual, non-personalized answers about the shipped Canadian Lipitor,
Luxturna, and metformin monographs only when deterministic policy and
exact-span evidence validation support every material claim. The product
has ONE runtime: the semantic Weaviate hybrid path with the
OpenAI-compatible transport. The repository is the durable deliverable.

Before editing, read the ADR index (`docs/adr/README.md`) plus any relevant
record, the nearest nested `AGENTS.md` per path, and adjacent tests/evals;
nested files never override the invariants below.

## Non-negotiable invariants

- Safety policy runs before retrieval or generation; urgent/refusal paths make zero RAG dependency calls. The semantic intent classifier is non-blocking and downward-only: it runs only on a deterministic answer and can only lower authority, never upgrade it.
- Failures (retrieval, generation, parsing, citation, timeout) only reduce authority to `abstain`; runtime task cancellation (`asyncio.CancelledError`) is a process-control signal and propagates to the boundary, never an abstention.
- Final user text is built from validated exact evidence quotations, never untrusted model claim text; `SupportedClaim` carries only validated citations (no `text` field), so display text is derived from quotes by the renderer and untrusted prose cannot be serialized.
- `answer` requires evidence; non-answer outcomes expose no evidence.
- Raw health queries, answers, prompts, evidence, identifiers, secrets: never logged (sanitized metadata only).
- No conversation state; nothing is persisted.
- Keep strict Pydantic boundaries and the stable disposition/reason-code vocabulary; a value change updates domain, safety, application, tests, eval cases, and ADRs.
- The one product is the semantic Weaviate hybrid runtime. There is no lexical fallback and no silent profile switch: a Weaviate/embedding outage produces a typed non-answer (`abstain`). The lexical BM25 profile exists only as the eval/benchmark comparison baseline.
- Never weaken a safety outcome, disposition, reason code, or proof to make a gate green.

## Ownership: code tests are mechanics; eval datasets are the language

- **Code tests** (`tests/`) prove the mechanics: policy precedence, zero
  call counts on refused/urgent paths, exact-span citation validation,
  import direction, fail-closed errors. Every behavior change needs focused
  unit/contract tests — that bar is unchanged.
- **Eval datasets** (`evals/*.yaml` + the tracked `evals/baseline.json`)
  own the language and behavior breadth: dispositions, reasons, hard gates,
  retrieval targets, holdouts. A behavior change that the reviewed cases do
  not cover needs a reviewed case (see `add-safety-case` /
  `add-retrieval-case`), accepted only via the review-gated
  `make eval-accept`. Datasets are the product evidence: never edit a case
  to make a gate pass, never tune gold labels after seeing results, and
  never touch a blind holdout.
- The eval suite is layered: an **offline tier** (deterministic BM25
  benchmark, fingerprint gate, blind holdouts, leak detection — runs
  everywhere) and a **live tier** (semantic backend against the real stack,
  hybrid-vs-lexical comparison, rerank ablation — runs with the demo stack
  up). `make check` runs the offline tier; `make demo-ready` gates the live
  stack.

## Architecture rules

- Import direction: `domain` imports nothing internal; `application` imports ports, not adapters; only `bootstrap.py` wires adapters and owns lifecycle; runtime never imports `tests`/`evals`.
- Trust: generated content is untrusted; `support_answer` is the only factory for supported content and fails closed; `rendering.py` never imports generation types. Provider SDKs live only in their named adapters (`adapters/retrieval/weaviate.py`, `adapters/agent/`, optional `adapters/generation/openai.py`); faults map to the `application/errors.py` taxonomy.
- Only `RagApplicationService` runs the lifecycle (policy -> retrieval -> evidence-presence check -> generation -> validation -> outcome); it catches only repository-owned typed errors; defects and `CancelledError` propagate to the boundary. The CLI renders only the final outcome by exhaustive match, never preliminary output.
- The Weaviate index is a rebuildable index over the canonical corpus — never a source of truth. The runtime verifies the pinned index manifest and fails closed on a missing, stale, or drifted index (`index reconcile` is the repair-proof command).
- Docs record exact commands and exit codes and stay consistent with `evals/baseline.json`; never claim unperformed verification.

## Canonical commands

```bash
uv python install 3.12
uv sync --locked
make check-fast       # fast inner loop: format, lint, mypy, docstrings, focused tests
make check            # authoritative offline gate: check-fast + full tests with coverage
                      # + offline eval + query-planning comparison + baseline verify
                      # + secret scan + mutation probes
make release-check    # release gate: check + wheel build + wheel smoke + clean tree
make eval             # full offline suite -> ignored artifacts/evals/latest
make verify-baseline  # compare fresh report vs accepted baseline
make eval-accept      # explicit, review-gated baseline update
make mutation-probes  # prove the suite still catches the five protected change classes
make audit            # explicit network-dependent dependency scan
MODELS_DIR=.artifacts/models make demo-models   # ONE-TIME ONNX export
make demo-up          # CPU demo stack (all health checks wait)
make demo-index       # corpus check + index build/reconcile/health
make demo-ready       # full readiness gate for the ONE semantic runtime
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
```

`make check` runs every static, test, and eval gate above; it is hermetic
and offline after sync. Wheel build/smoke run only in `make release-check`;
`make audit` is the only network-dependent gate. OpenAI-compatible generation
is opt-in (`uv sync --locked --group generation-openai`); the default sync,
CLI, eval, and wheel smoke run fully without the SDK.

## Repository skills

Load the relevant `.claude/skills/*/SKILL.md` before the matching task; each
carries its own trigger list, steps, and stopping rules. All seven paths
below exist in the repository.

| Skill | Trigger | Path |
| --- | --- | --- |
| `add-safety-case` | add a safety/boundary case; "what if a user asks about \<boundary\>" | `.claude/skills/add-safety-case/SKILL.md` |
| `add-retrieval-case` | add a retrieval/eval case; "why did this query retrieve the wrong chunk" | `.claude/skills/add-retrieval-case/SKILL.md` |
| `ask-monograph` | answer a healthcare question through the read-only `ask_monograph` MCP tool | `.claude/skills/ask-monograph/SKILL.md` |
| `run-quality-gates` | "run the gates", "verify nothing broke", "is the tree green" | `.claude/skills/run-quality-gates/SKILL.md` |
| `review-healthcare-safety` | pre-merge review of safety/application/domain changes; "is this refusal path safe" | `.claude/skills/review-healthcare-safety/SKILL.md` |
| `prepare-pr-evidence` | "prepare PR evidence", "write the PR description" | `.claude/skills/prepare-pr-evidence/SKILL.md` |
| `fresh-clone-smoke` | "verify from a cold clone", "wheel proof" | `.claude/skills/fresh-clone-smoke/SKILL.md` |

## Tests, evals, completion

- Tests are hermetic, synthetic, offline (branch coverage,
  `--cov-fail-under=85`); no real health information or personal identifiers
  in tests, fixtures, reports, or logs. Typed recording fakes at application
  ports; assert zero retriever/generator calls on refused or urgent requests.
- `evals/cases.yaml` + tracked `evals/baseline.json` are one reviewed
  evidence unit: `make eval`, verify (`make verify-baseline`), accept only
  via review-gated `make eval-accept`. Blind holdouts
  (`retrieval-holdout-v2/v3`, `behavior-holdout`) are frozen; the
  fingerprint gate (`evals.cli fingerprint --check`) fails on any query
  leak from a blind holdout into a development dataset or the route bank.
- Workflow: focused tests first; then `make check`, fix failures at root
  cause; commit only in-scope changes; never claim a gate ran without its
  exit code.

## Approval-required commands

Maintainer approval required for: `make audit` (online); wheel builds,
fresh-clone smokes, installs outside the checkout; corpus regeneration or
destructive migrations; optional OpenAI-compatible generation runs;
`make eval-accept` (baseline changes); any edit to a blind holdout or the
corpus manifest.

## Agent safety rules

- Never print or copy `.env`, tokens, secrets, raw health queries, or raw
  evidence into logs, reports, commits, or screenshots.
- Never weaken a reason code, hard gate, or expected label to pass a test;
  never update a baseline silently (`make eval-accept` after human review only).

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
