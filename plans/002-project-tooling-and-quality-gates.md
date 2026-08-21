# 002: Project tooling and quality gates

Status: DONE. Depends on 001.

Objective: make a fresh clone deterministic on Python 3.12.

Scope: `pyproject.toml`, `uv.lock`, `Makefile`, compatibility requirements, CI, README setup.

Done criteria: intentional dependency groups; `uv sync --locked --all-groups`; explicit Ruff and strict new-code mypy; pytest branch coverage; one `make check`; dependency audit; CI uses identical commands.

Verify: `uv sync --locked --all-groups && make check && make audit`.

STOP rather than force incompatible dependencies or hide a vulnerability.
