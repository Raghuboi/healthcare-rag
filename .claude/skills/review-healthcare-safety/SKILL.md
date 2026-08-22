---
name: review-healthcare-safety
description: Review safety/application/domain changes for authority order, forbidden calls, privacy, proof, architecture.
---

## Trigger

- "review this safety change", "is this refusal path safe"; pre-merge review of `safety/`/`application/`/`domain/` edits; read `AGENTS.md`, `docs/adr/0001-0002`, the diff.

## Checklist

1. **Authority order:** policy runs before retrieval/generation; urgent/refusal paths make zero dependency calls; rules cannot shadow or be shadowed (collision tests where multiple match).
2. **Forbidden calls & privacy:** no LLM classifier blocking authority; no provider SDK in domain/application; no new online dependency; raw queries/answers/prompts/evidence/identifiers never logged.
3. **Proof integrity:** every changed disposition/reason has a unit test and eval case; red cases never answer; monotonicity holds; no assertion weakened.
4. **Vocabulary:** disposition/reason-code vocabulary stable; renames propagate across layers
5. **Architecture:** import direction and ownership intact (`bootstrap.py` wires adapters, closes what it creates); only repository-owned typed errors caught in service; no Docker/Weaviate or hosted vector-store requirement without a measured ADR-backed decision.

## Output

Verdict (approve / request changes) with file:line references and follow-ups; record in PR evidence.

## Never

- Never approve weakening a safety outcome; never claim a check ran when only a source audit occurred.
