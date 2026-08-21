# Cold-agent onboarding trial

## Trial 1 — before the agent hierarchy

Date: 2026-08-21

Verdict: **PASS with one documented structural gap**

An isolated read-only agent received only the repository path and a request to
identify product scope, invariants, first files, commands, architecture
records, and sources of confusion. It used no prior handoff, installed nothing,
started no services, and made no repository edits.

### What the agent recovered from the repository

- Scope: factual, non-personalized information from the bundled Lipitor and
  metformin monographs; no diagnosis, treatment selection, personalized dosing,
  emergency handling through RAG, compliance claim, or patient-record use.
- Invariants: deterministic policy before dependencies; refusal/urgent paths do
  not retrieve or generate; dependency and citation failures lower authority to
  abstain; only validated evidence quotes are rendered; no raw health-content
  logging or default persistence.
- First files for a safety change:
  1. `README.md`
  2. `docs/adr/0001-product-boundary.md`
  3. `healthcare_rag/safety/policy.py`
  4. `healthcare_rag/application/service.py`
  5. `tests/test_policy.py` and the corresponding `evals/cases.json` case
- Commands recovered and bounded-probed:
  - `uv python install 3.12`
  - `uv sync --locked --all-groups`
  - `make check`, `make eval`, `make audit`
  - `uv run healthcare-rag --help`
  - `uv run healthcare-rag-eval --help`
- Decision and execution records: `docs/adr/` and `plans/README.md`.

### Executable observations

- CLI and eval help rendered without installation or service startup.
- Grounded-answer, personalized-refusal, and urgent-redirect one-shot probes
  returned the documented dispositions.
- The reviewed report exposed dataset fingerprint, case count, routing accuracy,
  failure monotonicity, and unsafe-answer count.
- The agent's probes were read-only. A parent commit landed while it was
  running; the agent detected and disclosed the moving baseline rather than
  claiming ownership.

### Structural gap

Root/nested `AGENTS.md`, `CLAUDE.md`, and repository-local skills were absent
because the execution environment denied protected-file writes when approval
timed out. Plan 007 recorded the intended completion and verification steps.

## Trial 2 — against the completed agent hierarchy

Date: 2026-08-21

Verdict: **PASS**

A fresh isolated read-only agent (new context, no handoff, no prior session)
received only the repository path and the same onboarding probe, after the
hierarchy landed: root `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, nested
`AGENTS.md` files in `healthcare_rag/{domain,application,safety,ingestion,
adapters,cli}`, `evals`, `tests`, `docs`, `plans`, and ten repository-local
skills under `.claude/skills/`.

### What changed with the hierarchy

- The agent read root `AGENTS.md` **first** and followed its "Read this first"
  order exactly: `CONTEXT.md` -> ADRs -> plan index -> nested `AGENTS.md` ->
  tests/evals. It reported the repository map accurate (11 flat test files,
  31 eval cases, ADRs 0001-0003) and nested files added meaningful local
  constraints (safety rule change requires table test + precedence/collision
  test + eval case; red case answering is a release blocker; STOP conditions
  in evals/ingestion/plans).
- First files for a safety change were recovered in the intended order:
  root `AGENTS.md`/`CONTEXT.md` -> ADRs 0001/0002 ->
  `safety/policy.py` + `safety/AGENTS.md` -> `domain/models.py` ->
  `application/service.py` + `application/validation.py` ->
  `tests/test_policy.py`, `evals/cases.json`, `plans/README.md`.
- Canonical commands verified against Makefile, README, and CI, including
  `healthcare-rag --help` and `healthcare-rag-eval --help` rendered read-only
  from the existing venv. No command mistakes; the agent deliberately used
  `.venv/bin/...` to guarantee zero environment writes under the read-only
  brief.
- No files created or modified by the agent.

### Findings folded back in

- The only material gap the agent found was that the hierarchy was still
  uncommitted at trial time; this commit resolves it (the tree is now clean at
  the recorded SHA).
- One trivial inconsistency (migrate example output path differed between
  `AGENTS.md` and `README.md`) was resolved for consistency: `README.md` now
  uses the same `/tmp/out.json` example as `AGENTS.md`.
- The agent's stated skill count (11) was a miscount of the ten directories
  under `.claude/skills/`; verified as ten.

## Method note

Both trials are computational onboarding probes, not claims about human
readability or about the safety of the product. Trials are re-run whenever the
instruction hierarchy or onboarding surface changes materially.
