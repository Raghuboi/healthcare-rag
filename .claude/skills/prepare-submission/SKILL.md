---
name: prepare-submission
description: Prepare final submission evidence: memo, video, links, SHA, and cold-access checklist.
---

Prepare final submission evidence: memo, video, links, SHA, and cold-access
checklist.

## Trigger

- "prepare submission", "final closeout", "update the memo/evidence",
  before sharing the repository or the technical writeup.

## Prerequisites

- Read `docs/submission/video-plan.md`, `docs/submission/technical-writeup.md`,
  and plan 008.

## Steps

1. Verify current evidence: `git rev-parse HEAD`, `git status --short --branch`,
  `make check` exit 0, `make audit` clean, eval report current.
2. Update `docs/submission/technical-writeup.md` to match repository state;
   rebuild and validate the DOCX (`make docx`,
   `uv run pytest tests/test_submission_docx.py -q`).
3. Walk the submission checklist (memo, video plan, links, SHA, cold-access):
   mark each item done only when backed by an executable artifact or operator
   confirmation.
4. Verify repository remote state: `git fetch --all --prune`,
   `git branch -vv`, confirm `origin/main` matches local HEAD after push.
5. For links: never fabricate a video URL, Google Doc URL, or access check
   that was not actually performed; list operator-owned items explicitly.

## Output

Updated `docs/submission/technical-writeup.md` (+ DOCX) and a completed
checklist recorded in plan 008.

## STOP conditions

- Evidence ledger points to stale artifacts; any gate red; links unverified.

## Never automatically

- Never claim an incognito/access check was performed without doing it; never
  guess recipient emails or collaborators.
