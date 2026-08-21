# 001: Baseline and characterization

Status: DONE

Objective: prove the private baseline and capture executable setup/safety evidence before edits.

Steps: record private/upstream commits and trees; run README entry point, Compose parse, and compileall; inspect preliminary output, fail-open validation, history persistence, dependencies, chunk schema, and test/CI inventory.

Verification: `git diff --name-only HEAD..upstream/main`, baseline commands, and `docs/submission/baseline-evidence.md`.

STOP if private/upstream trees differ materially or any command requires a real credential. The observed trees were identical and no credentialed path was claimed.
