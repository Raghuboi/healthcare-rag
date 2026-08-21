# 004: Fail-closed application flow

Status: DONE. Depends on 003.

Objective: make one application service own response authority.

Flow: policy, deterministic retrieval, generation, exact-span validation, final rendering. No preliminary output. Failures lower authority to abstain. Refusal and urgent paths call no external dependency. Default history retains nothing.

Done criteria: narrow Protocol ports, constructor injection, typed failures/reasons, sanitized metadata logging, final-only CLI, failure-injection and forbidden-call tests.

Verify: `uv run pytest -q tests/test_application.py tests/test_validation.py tests/test_cli.py` and one-shot CLI smokes.
