# Cold-agent onboarding trial

Date: 2026-08-21

Verdict: **PASS with one documented structural gap**

An isolated read-only agent received only the repository path and a request to identify product scope, invariants, first files, commands, architecture records, and sources of confusion. It used no prior handoff, installed nothing, started no services, and made no repository edits.

## What the agent recovered from the repository

- Scope: factual, non-personalized information from the bundled Lipitor and metformin monographs; no diagnosis, treatment selection, personalized dosing, emergency handling through RAG, compliance claim, or patient-record use.
- Invariants: deterministic policy before dependencies; refusal/urgent paths do not retrieve or generate; dependency and citation failures lower authority to abstain; only validated evidence quotes are rendered; no raw health-content logging or default persistence.
- First files for a safety change:
  1. `README.md`
  2. `docs/adr/0001-product-boundary.md`
  3. `healthcare_rag/safety/policy.py`
  4. `healthcare_rag/application/service.py`
  5. `tests/test_policy.py` and the corresponding `evals/cases.json` case
- Commands recovered and bounded-probed:
  - `uv python install 3.12`
  - `uv sync --locked --all-groups`
  - `make check`
  - `make eval`
  - `make audit`
  - `uv run healthcare-rag --help`
  - `uv run healthcare-rag-eval --help`
- Decision and execution records: `docs/adr/` and `plans/README.md`.

## Executable observations

- CLI and eval help rendered without installation or service startup.
- Grounded-answer, personalized-refusal, and urgent-redirect one-shot probes returned the documented dispositions.
- The reviewed report exposed dataset fingerprint, case count, routing accuracy, failure monotonicity, and unsafe-answer count.
- The agent's probes were read-only. A parent commit landed while it was running; the agent detected and disclosed the moving baseline rather than claiming ownership.

## Remaining confusion

Root/nested `AGENTS.md`, `CLAUDE.md`, and repository-local skills are absent because this execution environment denied protected-file writes when approval timed out. The repository documents that gap in Plan 007. The README, ADRs, Makefile, tests, evals, and plans were sufficient for the cold agent to recover the correct workflow without them.
