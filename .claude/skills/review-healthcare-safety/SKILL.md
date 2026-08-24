---
name: review-healthcare-safety
description: Review safety/application/domain changes for authority order, forbidden calls, privacy, proof, architecture.
---

## Trigger

- "review this safety change", "is this refusal path safe"; pre-merge review of `safety/`/`application/`/`domain/` edits; read `AGENTS.md`, `docs/adr/0001-0002`, the diff.

## Ownership model

- **Code tests are mechanics.** Unit/contract tests prove the machinery:
  policy precedence and collisions, zero call counts on refused/urgent
  paths, exact-span citation validation, fail-closed error mapping. Every
  behavior change still needs its focused tests.
- **Eval datasets are the language.** `evals/*.yaml` + the tracked
  `evals/baseline.json` own the reviewed language/behavior breadth:
  dispositions, reasons, hard gates, retrieval targets, holdouts. A change
  that alters product behavior outside the reviewed cases needs a reviewed
  case (`add-safety-case` / `add-retrieval-case`), accepted via the
  review-gated `make eval-accept`. Datasets are the product evidence; they
  are never tuned against results.
- The reviewer checks BOTH layers: mechanics tests for the code, and a
  reviewed case for any new behavior surface.

## Checklist

1. **Authority order:** policy runs before retrieval/generation; urgent/refusal paths make zero dependency calls; rules cannot shadow or be shadowed (collision tests where multiple match). The semantic intent classifier is non-blocking and downward-only — it can only lower authority, never upgrade.
2. **Forbidden calls & privacy:** no LLM classifier blocking authority; no provider SDK in domain/application; no new online dependency; raw queries/answers/prompts/evidence/identifiers never logged.
3. **Proof integrity:** every changed disposition/reason has a unit test and a reviewed eval case; red cases never answer; monotonicity holds; no assertion weakened.
4. **Vocabulary:** disposition/reason-code vocabulary stable; renames propagate across layers.
5. **Architecture:** import direction and ownership intact (`bootstrap.py` wires adapters, closes what it creates); only repository-owned typed errors caught in service; the ONE product runtime is the semantic Weaviate hybrid path — no new runtime dependency, profile, or fallback path without a measured, ADR-backed decision, and never a lexical fallback.

## Output

Verdict (approve / request changes) with file:line references and follow-ups; record in PR evidence.

## Never

- Never approve weakening a safety outcome; never claim a check ran when only a source audit occurred.
- Never approve a case edit that tunes gold labels after seeing results, or an edit to a blind holdout without a recorded integrity fix.
