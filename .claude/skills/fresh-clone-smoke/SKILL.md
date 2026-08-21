---
name: fresh-clone-smoke
description: Verify the repository from a cold clone and installed wheel without secrets.
---

Verify the repository from a cold clone and installed wheel without secrets.

## Trigger

- "verify from a cold clone", "fresh clone smoke", "wheel proof",
  "does the packaged CLI work outside the checkout".

## Prerequisites

- Git and `uv` on PATH; Python 3.12 (uv can install it).
- Network access for dependency download (this skill is inherently online).

## Steps

1. Record source SHA and clean status:
   `git rev-parse HEAD && git status --short --branch`.
2. Clone into a new temp directory; never reuse the operator checkout.
3. `uv python install 3.12 && uv sync --locked --all-groups && make check`.
4. `make audit` (network dependency scan).
5. `uv build`; install the wheel into a separate venv outside the clone
   (`uv venv /tmp/... && uv pip install --python /tmp/.../bin/python dist/*.whl`).
6. From the wheel venv run: `healthcare-rag --help`,
   `healthcare-rag "What adverse reactions are listed for Lipitor?"`,
   `healthcare-rag-eval --help`, and the offline eval
   (`healthcare-rag-eval --dataset evals/cases.json` if supported by the packaged CLI,
   else `uv run python -m evals.runner --dataset evals/cases.json` inside the clone).
7. Write `artifacts/fresh-clone/report.json`: commands, exit codes, durations,
   source SHA, wheel hash, report hashes.

## Output schema

`artifacts/fresh-clone/report.json` with fields: `sha`, `commands: [{command, exit_code, duration_s}]`,
`wheel_sha256`, `report_sha256`, `passed: bool`.

## STOP conditions

- Dirty tree, secret request, model download, live provider call, or mismatch
  with documented commands.
- Never point the wheel smoke at a production/real key.

## Never automatically

- Never install into the operator's active environment; never run OpenAI
  generation; never modify the clone's `evals/cases.json` or reports.
