# 008: Final verification and submission

Status: IN PROGRESS. Depends on 001-007.

Automated sequence: fresh `make check`; `make audit`; one-shot answer/refuse/urgent/unsupported smokes; deterministic migration smoke; DOCX health/structure/text checks; secret/private-content scan; clean-clone `uv sync --locked --all-groups && make check`.

Update `docs/submission/technical-writeup.md`, rebuild/validate the DOCX, record final SHA, and verify repository remote state.

Operator-owned completion: record the five-minute video, upload/share the Google Doc, grant requested collaborator access, and verify all links in an incognito session. Never fabricate these links or claim access checks that were not performed.
