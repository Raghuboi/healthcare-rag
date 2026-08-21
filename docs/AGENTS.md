# Docs guide

Read root `AGENTS.md` first.

## Owns

- `docs/adr/` — accepted architecture decisions (0001 product boundary,
  0002 fail-closed flow, 0003 reproducible local baseline) with context,
  decision, consequences, alternatives, and reopen triggers. ADRs do not
  repeat implementation instructions.
- `docs/submission/` — submission evidence: `baseline-evidence.md`,
  `technical-writeup.md` (+ generated `technical-writeup.docx`),
  `video-plan.md`, `cold-agent-trial.md`.

## Rules

- Evidence files record exact commands, exit codes, and SHAs; never claim a
  command ran when only a source audit occurred.
- Keep real health information and personal identifiers out of reports,
  screenshots, and the writeup; existing examples are synthetic.
- After editing `technical-writeup.md`, rebuild the DOCX and validate it:
  `make docx` (see `scripts/build_submission_docx.py`).
- The writeup and ADRs must match current repository state; update them when
  the code or plans change materially.
- Never fabricate links, access checks, or verification that was not performed.

## Commands

```bash
make docx
uv run pytest tests/test_submission_docx.py -q
make check
```
