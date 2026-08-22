---
name: review-healthcare-safety
description: Review policy/application changes for authority order, forbidden calls, privacy, and proof integrity.
---

Review policy/application changes for authority order, forbidden calls,
privacy, and proof integrity.

## Trigger

- "review this safety change", "is this refusal path safe",
  pre-merge review of any `safety/`, `application/`, or `domain/` edit.

## Prerequisites

- Read `AGENTS.md`, `docs/adr/0001-product-boundary.md`,
  `docs/adr/0002-fail-closed-flow.md`, and the diff under review.

## Review checklist

1. **Authority order:** policy still runs before retrieval/generation; urgent
   and refusal paths perform zero dependency calls (tests assert it).
2. **Precedence:** new rules cannot be shadowed or shadow existing rules
   unexpectedly; collision tests exist where multiple rules match.
3. **Forbidden calls:** no LLM classifier as blocking authority; no provider
   SDK import in domain/application; no new online dependency in the default
   path.
4. **Privacy:** raw queries/answers/prompts/evidence/identifiers are not
   logged or serialized; sensitive text excluded from repr.
5. **Proof integrity:** every changed disposition/reason has a unit test and a
   reviewed eval case; red cases still never answer; failure monotonicity
   holds; no assertion weakened to pass.
6. **Vocabulary:** disposition/reason-code vocabulary stayed stable; any
   rename updated domain, safety, application, tests, evals, CONTEXT.md, ADRs.

## Output

Verdict (approve / request changes) with file:line references and a list of
required follow-ups. Record it in the PR evidence block.

## Never automatically

- Never approve a change that weakens a safety outcome; never claim a runtime
  check ran when only a source audit occurred.
