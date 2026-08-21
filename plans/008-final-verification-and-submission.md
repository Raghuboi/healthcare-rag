# 008: Final verification and submission

Status: PARTIAL. Depends on 001-007.

Automated sequence: fresh `make check`; `make audit`; one-shot answer/refuse/urgent/unsupported smokes; deterministic migration smoke; DOCX health/structure/text checks; secret/private-content scan; clean-clone `uv sync --locked --all-groups && make check`.

Update `docs/submission/technical-writeup.md`, rebuild/validate the DOCX, record final SHA, and verify repository remote state.

Automated verification completed before the adversarial follow-up: locked sync, 49 tests, 91.40% coverage, 24-case eval, urgent redirect, and grounded answer all exited 0. The follow-up adds expanded adversarial cases, grounding-safe rendering, canonical migration/runtime compatibility, packaged-corpus smoke coverage, dataset fingerprints, routing/failure metrics, and a secret scan; final clean-clone evidence is recorded at closeout.

Operator-owned completion: approve protected agent-instruction files, record the five-minute video, upload/share the Google Doc, grant requested collaborator access, and verify all links in an incognito session. Never fabricate these links or claim access checks that were not performed.
