# 007: Agent-native repository and CI

Status: PARTIAL. Depends on 002-006.

Objective: let a fresh coding agent find scope, invariants, commands, and evidence without reading the entire repository.

Completed: ADRs, exact README commands, CI, PR evidence template, executor plans, stable eval commands, submission generator, and a read-only cold-agent trial recorded at `docs/submission/cold-agent-trial.md`.

Blocked: the environment's protected-file guard denied root/nested `AGENTS.md`, `CLAUDE.md`, and repository-local skill writes because interactive approval timed out. Do not bypass that guard. An operator must explicitly approve those protected files, then repeat the cold-agent trial against the added hierarchy.

Verify completed surfaces with `make check`, CI YAML review, and plan/ADR link checks.
