# Submission evidence ledger

Rules: no claim enters the memo until the row is VERIFIED; preserve failed and
negative experiments; record repository-produced evidence separately from
independently rerun evidence; never paste secrets or raw health text here.

| ID | Claim | Command / artifact | Base SHA | Head SHA | Result | Status |
| --- | --- | --- | --- | --- | --- | --- |
| E-001 | Authoritative gate passes | `make check` | 983849d | 3364d8b | exit 0 (format, Ruff, strict mypy, 65 tests, 91.27% branch coverage, 31/31 eval, secret scan) | VERIFIED |
| E-002 | Dependency audit clean | `make audit` | 983849d | 3364d8b | exit 0; no known vulnerabilities in auditable dependencies | VERIFIED |
| E-003 | Offline eval deterministic | `make eval`; `evals/reports/latest/report.json` | 983849d | 3364d8b | 31/31 passed; 100% routing accuracy; 100% failure monotonicity; 0 unsafe answers; unchanged inputs leave tree clean | VERIFIED |
| E-004 | Disposition smokes | `uv run healthcare-rag "..."` x4 | 983849d | 3364d8b | grounded_answer / personalized_medical_advice / urgent_medical_situation / unsupported_product | VERIFIED |
| E-005 | Chunk migration deterministic | `uv run healthcare-rag-migrate-chunks ...` x2 | 983849d | 3364d8b | 119 chunks; byte-identical output (sha256 equal, `cmp` clean) | VERIFIED |
| E-006 | DOCX health | `make docx`; `uv run pytest tests/test_submission_docx.py` | 983849d | 3364d8b | rebuilt from reviewed Markdown; 2/2 docx tests passed | VERIFIED |
| E-007 | Wheel builds | `uv build` | 983849d | 3364d8b | dist/healthcare_rag-0.2.0 wheel + sdist built | VERIFIED |
| E-008 | Remote state | `git fetch --all --prune`; `git ls-remote`; GitHub API | 983849d | 1bf93d7 | origin/main == local HEAD; repo is PRIVATE (anonymous HTTPS/API denied: clean-env `ls-remote` -> "Repository not found", API 404); authenticated git/SSH works; visibility per freeze rule "private until ready" | VERIFIED |
| E-009 | Cold-agent onboarding (hierarchy) | `docs/submission/cold-agent-trial.md` trial 2 | 983849d | 3364d8b | PASS; fresh agent read root AGENTS.md first, recovered scope/invariants/commands, zero writes | VERIFIED |
| E-010 | Agent hierarchy committed | `git status --short --branch`; `git log --oneline -1` | 983849d | 3364d8b | clean tree at 3364d8b; 24 files (root/nested AGENTS.md, CLAUDE.md, CONTEXT.md, 10 `.claude/skills/`) | VERIFIED |
| E-011 | Fresh clone + wheel proof at final SHA | clean clone -> `uv sync --locked --all-groups` -> `make check` -> `make audit` -> `uv build` -> wheel venv -> packaged CLI + eval | 3364d8b | 3364d8b | clone SHA matched (clone used local credential helper; repo is private by design); make check/audit/build/wheel install exit 0; wheel CLI: grounded_answer / personalized_medical_advice / urgent_medical_situation; wheel-only eval 31/31 (routing 1.0, monotonicity 1.0, unsafe 0) from site-packages outside checkout | VERIFIED |
| E-012 | Five-minute video recorded | `docs/submission/video-plan.md` + `/tmp/nymble-demo.sh` | 3364d8b | 3364d8b | operator-owned | PENDING-OPERATOR |
| E-013 | Google Doc uploaded/shared with video link | `docs/submission/technical-writeup.md` (source) | 3364d8b | 3364d8b | operator-owned; no destination account supplied | PENDING-OPERATOR |
| E-014 | Collaborators granted | GitHub settings + Google Doc sharing | 3364d8b | 3364d8b | operator-owned; add `@timpowellgit` only after freeze | PENDING-OPERATOR |
| E-015 | Links verified incognito | repository / Google Doc / video in unauthenticated session | 3364d8b | 3364d8b | operator-owned | PENDING-OPERATOR |
| E-016 | References submitted | operator checklist (two references, direct manager + technical lead) | — | — | operator-owned | PENDING-OPERATOR |
| E-017 | Submission sent before deadline | Tuesday, August 25, 2026 5 p.m. PT | — | — | operator-owned | PENDING-OPERATOR |

Historical note: the implementation-commit closeout at `51129ce` (fresh GitHub
clone, full gates, wheel build, urgent redirect, supported answer, non-editable
wheel outside checkout) is recorded in `plans/008` and was re-verified
in-place at `983849d`/`3364d8b`; a fresh-clone re-run at `3364d8b` is row
E-011.
