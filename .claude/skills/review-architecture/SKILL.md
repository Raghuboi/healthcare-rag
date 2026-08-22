---
name: review-architecture
description: Review import direction, resource ownership, exception handling, and composition rules.
---

Review import direction, resource ownership, exception handling, and
composition rules.

## Trigger

- "review this architecture change", "check import direction",
  pre-merge review of any structural/module move or new dependency.

## Prerequisites

- Read `AGENTS.md`, the package guide `src/healthcare_rag/AGENTS.md`, relevant
  ADRs, and the diff under review.

## Review checklist

1. **Import direction:** `domain` imports nothing internal; `application`
   imports ports, not adapters; `adapters` implements ports; only
   `bootstrap.py` wires concrete adapters; runtime never imports
   `tests`/`evals`.
2. **Resource ownership:** provider clients/files opened once at composition
   and closed by the owner; no global SDK clients; no import-time
   provider/filesystem work.
3. **Exception handling:** only repository-owned typed errors are caught in
   the service boundary; unexpected defects propagate to the process boundary;
   no bare `except` that converts defects into answers.
4. **Trust boundaries:** strict Pydantic models unchanged; generated vs
   supported content remain separate types.
5. **Proof:** mypy strict passes for touched modules; branch coverage holds;
   eval unchanged or verified against the accepted baseline.

## Output

Verdict (approve / request changes) with file:line references and follow-ups.
Record in the PR evidence block.

## Never automatically

- Never approve a change that reintroduces the removed orchestrator path,
  default disk history, fuzzy citation validation, or a Docker/Weaviate
  runtime requirement without a measured ADR-backed decision.
