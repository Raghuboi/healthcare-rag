# Plans guide

Read root `AGENTS.md` first.

## Owns

`plans/README.md` — the authoritative plan/status index — and the numbered
plan files (`001`-`008`) that serve as execution contracts.

## Rules

- Every active plan records: baseline commit, current-state facts, exact scope
  and out-of-scope, ordered steps, command + expected result per step,
  machine-checkable done criteria, STOP conditions, and evidence.
- Update a plan's status and evidence in `plans/README.md` when work completes;
  never mark a plan DONE without executable evidence (gate exit codes, SHAs).
- Before executing a plan after any delay, re-check `HEAD`, `git status`, and
  in-scope file drift (world-shift check).
- Plans in `archive/` or historical bundles are not executable; reconcile any
  borrowed idea against live `main` and an active plan.
- Never weaken a disposition, reason code, or proof to make a plan's gate pass.

## Commands

```bash
git status --short --branch
git rev-parse HEAD
git diff --stat <baseline>..HEAD
```
