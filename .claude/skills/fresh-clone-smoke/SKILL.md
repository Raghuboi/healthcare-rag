---
name: fresh-clone-smoke
description: Verify the repository from a cold clone and installed wheel without secrets.
---

Verify the repository from a cold clone and installed wheel without secrets.

## Trigger

- "verify from a cold clone", "fresh clone smoke", "wheel proof", "does the packaged CLI work outside the checkout".

## Prerequisites

- Git and `uv` on PATH; Python 3.12 (uv can install it); network for dependency download (inherently online).

## Steps

1. Record source SHA and clean status: `git rev-parse HEAD && git status --short --branch`.
2. Clone into a new temp directory; never reuse the active checkout.
3. `uv python install 3.12`, `uv sync --locked`, `make check`.
4. `uv build`; install the wheel into a separate venv.
5. From the wheel venv run: `healthcare-rag --help`, `healthcare-rag "What adverse reactions are listed for Lipitor?"`, `healthcare-rag-eval --help`, and the offline eval (`healthcare-rag-eval run --output /tmp/fresh-clone-eval`).
6. Write `artifacts/fresh-clone/report.json`: commands, exit codes, durations, SHA, wheel hash.

## Output

`artifacts/fresh-clone/report.json`: `sha`, `commands`, `wheel_sha256`, `report_sha256`, `passed`.

## STOP conditions

- Dirty tree, secret request, model download, live provider call, or command mismatch.
- Never point the wheel smoke at a production/real key; never install into the active environment; never run OpenAI generation; never modify the clone's eval dataset or tracked baseline.
