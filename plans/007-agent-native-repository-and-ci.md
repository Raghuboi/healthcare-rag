# 007: Agent-native repository and CI

Status: DONE. Depends on 002-006.

Objective: let a fresh coding agent find scope, invariants, commands, and evidence without reading the entire repository.

Completed: ADRs, exact README commands, CI, PR evidence template, executor plans, stable eval commands, submission generator, and a read-only cold-agent trial recorded at `docs/submission/cold-agent-trial.md`.

Hierarchy landed (operator-approved 2026-08-21): root `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`; nested `AGENTS.md` in `healthcare_rag/{domain,application,safety,ingestion,adapters,cli}`, `evals`, `tests`, `docs`, `plans`; ten repository-local skills under `.claude/skills/` (`fresh-clone-smoke`, `run-quality-gates`, `add-safety-case`, `add-retrieval-case`, `benchmark-retrieval`, `review-healthcare-safety`, `review-architecture`, `migrate-corpus`, `prepare-pr-evidence`, `prepare-submission`).

Cold-agent trial re-run against the hierarchy: PASS. The fresh agent read root `AGENTS.md` first, followed its prescribed order, recovered scope/invariants/first-files/commands without a handoff, and made no edits. Full record in `docs/submission/cold-agent-trial.md`.

Verify completed surfaces with `make check` (exit 0 at hierarchy commit), CI YAML review, and plan/ADR link checks.
