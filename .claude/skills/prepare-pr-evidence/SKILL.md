---
name: prepare-pr-evidence
description: Summarize commands, reports, risks, and AI artifacts for a PR using the repository template.
---

Summarize commands, reports, risks, and AI artifacts for a PR using the
repository template.

## Trigger

- "prepare PR evidence", "write the PR description", before opening a pull
  request.

## Prerequisites

- Read the repository pull request template
  (`.github/pull_request_template.md`) and the relevant plan file.

## Steps

1. Collect executable evidence: `make check` exit code, focused test results,
   eval report summary (routing accuracy, failure monotonicity, unsafe
   answers), `make audit` result, and the HEAD SHA.
2. Summarize: scope (linked plan + ADRs), what changed, why, risks and STOP
   conditions honored, and what was deliberately not changed.
3. Disclose AI involvement honestly: which artifacts were agent-generated and
   which were human-reviewed; never claim a command ran when only a source
   audit occurred.
4. Fill the PR description from the template; reference exact paths and
   exit codes; keep real health data and identifiers out.

## Output

PR description text + a short evidence block in the plan file
(`plans/README.md` status row and the plan's evidence section).

## STOP conditions

- Any gate is red; evidence links point to stale reports; the template asks
  for a field you cannot back with executed commands.

## Never automatically

- Never fabricate gate results, coverage numbers, or reviewer sign-off.
