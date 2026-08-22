# 008: Final verification and submission

Status: PARTIAL. Depends on 001-007.

Automated sequence: fresh `make check`; `make audit`; one-shot answer/refuse/urgent/unsupported smokes; deterministic migration smoke; DOCX health/structure/text checks; secret/private-content scan; clean-clone `uv sync --locked --all-groups && make check`.

Update `docs/submission/technical-writeup.md`, rebuild/validate the DOCX, record final SHA, and verify repository remote state.

Final automated closeout at implementation commit `51129ce`: a fresh GitHub clone completed locked sync, 65 tests, 91.27% branch-aware coverage, 31/31 eval with 100% routing and failure monotonicity, secret scan, dependency audit, wheel build, urgent redirect, and supported interaction answer. A non-editable wheel installed outside the checkout also ran the packaged CLI and eval successfully.

Closeout re-verification at `983849d` + agent-hierarchy commit (2026-08-21): `make check` exit 0 (65 tests, 91.27% branch coverage, 31/31 eval, secret scan passed); `make audit` exit 0 (no known vulnerabilities); one-shot answer/refuse/urgent/unsupported smokes returned `grounded_answer` / `personalized_medical_advice` / `urgent_medical_situation` / `unsupported_product`; DOCX rebuilt and validated (`test_submission_docx.py` 2 passed); `uv build` succeeded; remote state verified: `origin/main` in sync with local HEAD; repository is private (anonymous access denied; authenticated git/SSH works), consistent with the freeze rule's "keep private until ready" (operator may publish after freeze). Plan 007 hierarchy added (root/nested `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, 10 `.claude/skills/`), cold-agent trial re-run against the hierarchy and recorded at `docs/submission/cold-agent-trial.md`.

Fresh-clone + wheel proof at `3364d8b` (2026-08-21): HTTPS clone SHA-matched (credential-assisted; the repo is private by design until freeze); `uv sync --locked --all-groups`, `make check`, `make audit`, `uv build`, and wheel install into a separate venv all exit 0; packaged CLI returned `grounded_answer` / `personalized_medical_advice` / `urgent_medical_situation` from the wheel venv; wheel-only 31-case eval passed 31/31 (routing 1.0, failure monotonicity 1.0, unsafe 0) with the dataset from installed site-packages, run from outside the checkout. Evidence ledger: `docs/submission/evidence-ledger.md` (rows E-001..E-011 VERIFIED; E-012..E-017 operator-owned). ADR 0004 records the measured-retrieval decision (BM25 baseline promoted; dense/RRF/rerank promotion gated on evidence).

Operator-owned completion: record the five-minute video from `docs/submission/video-plan.md`, upload/share the Google Doc, place the video link in that document, grant the requested repository/document collaborators, and verify all links in an incognito session. No destination email/account was supplied; do not guess recipients or fabricate links/access checks.
