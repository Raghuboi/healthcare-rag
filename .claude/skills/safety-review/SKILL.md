---
name: safety-review
description: Pre-merge review of safety/application/domain changes for authority order, forbidden calls, privacy, proof, and architecture.
---

Pre-merge review of safety/application/domain changes for authority order, forbidden calls, privacy, proof, and architecture.

## Trigger

- "review this safety change", "is this refusal path safe"; pre-merge review of `safety/`/`application/`/`domain/` edits. Read `AGENTS.md`, `docs/adr/0001`, `docs/safety.md`, and the diff.

## Ownership model

- **Code tests are mechanics.** Unit/contract tests prove the machinery:
  policy precedence and collisions, zero call counts on refused/urgent
  paths, exact-span citation validation, fail-closed error mapping. Every
  behavior change still needs its focused tests.
- **Eval datasets are the language.** `tests/evaluation/cases/*.yaml` + the tracked
  `tests/evaluation/baseline.json` own the reviewed language/behavior breadth:
  dispositions, reasons, hard gates, retrieval targets, holdouts. A change
  that alters product behavior outside the reviewed cases needs a reviewed
  case (`add-eval-case`), accepted via the review-gated `uv run python -m tests.evaluation eval-accept`.
  Datasets are never tuned against results.
- The reviewer checks BOTH layers: mechanics tests for the code, and a
  reviewed case for any new behavior surface.

## Checklist

1. **Authority order:** policy runs before retrieval/generation; urgent/refusal paths make zero dependency calls; rules cannot shadow or be shadowed (collision tests where multiple match). Policy is fully deterministic — there is no semantic intent stage, so no model can affect any outcome.
2. **Run-mode invariance:** dispositions and reason codes are identical in `reference` and `auto` modes; a degraded backend can only lower authority to `abstain`, never change a disposition. Backends resolve at startup only; there is no mid-request retrieval switch.
3. **Forbidden calls & privacy:** no LLM classifier blocking authority; no provider SDK in domain/application; raw queries/answers/prompts/evidence/identifiers never logged.
4. **Proof integrity:** every changed disposition/reason has a unit test and a reviewed eval case; red cases never answer; monotonicity holds; no assertion weakened; the active reranker's identity is preserved where the reference profile requires it.
5. **Exact validation:** `answer` requires non-empty validated evidence; non-answer outcomes expose no evidence; final text derives from validated quotations only.
6. **Architecture:** import direction holds (domain -> application ports -> adapters, composition root only); runtime never imports `tests`/`evals`.

## Stopping rules

- Any checklist item fails and the fix would require weakening a safety outcome, disposition, reason code, or proof.
- A red safety case answers, or a refusal path makes a downstream dependency call.
