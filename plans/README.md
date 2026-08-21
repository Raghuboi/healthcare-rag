# Executor plan index

Planning baseline: `08b987b6c4c0e9d40b4cc48786ab8ebb72162f85` (tree-identical to upstream `18c4633`).

| Plan | Status | Evidence |
| --- | --- | --- |
| 001 baseline and characterization | DONE | `docs/submission/baseline-evidence.md` |
| 002 project tooling and quality gates | DONE | `pyproject.toml`, `uv.lock`, `Makefile`, CI |
| 003 healthcare domain contract | DONE | policy/domain tests and ADR 0001 |
| 004 fail-closed application flow | DONE | application/CLI tests and ADR 0002 |
| 005 retrieval provenance and chunking | DONE | local retriever, ingestion schema/CLI/tests |
| 006 evaluation and experiment loop | DONE | `evals/cases.json`, runner, latest report |
| 007 agent-native repository and CI | PARTIAL | CI/ADRs/plans/cold-agent trial done; protected AGENTS/CLAUDE writes require operator approval |
| 008 final verification and submission | PARTIAL | clean-clone gates passed; protected instructions and video/Google Doc links are operator-owned |

Every executor must compare the live tree with the baseline/current final commit, read relevant ADRs, run focused tests, then run `make check`. Never weaken a disposition, reason code, or proof to make a gate pass.
