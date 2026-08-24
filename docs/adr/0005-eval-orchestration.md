# 0005: Retain repository-owned deterministic eval orchestration

- Status: Accepted
- Date: 2026-08-22

## Context

The deterministic eval core owns healthcare-specific case semantics,
stage observations, metrics, hard gates, canonical report bytes, and process
exit rules. A bounded experiment tested Pydantic Evals 2.33.0 as a generic
orchestration layer over the then-current 55-case dataset (the reviewed
suite now has 67 cases plus a separate 6-case retrieval holdout) and
repository task/report functions.

The experiment proved several positive properties:

- all `CaseResult` values matched the repository runner at concurrency 1
  and 4;
- canonical report bytes were identical;
- typed YAML round-trip succeeded after explicitly registering the custom
  evaluator type;
- editor JSON Schema generation succeeded; and
- no hosted service or Logfire runtime was required.

The measured trade-offs did not demonstrate simplification:

| measure | repository runner | Pydantic Evals adapter |
| --- | ---: | ---: |
| wall time (55 cases at the time) | 51.69 ms | 1505.94 ms serial / 1466.76 ms bounded |
| new framework-specific logical lines | 0 | 225 |
| deleted custom-runner lines | n/a | 0 |
| cold framework import median | n/a | 322.74 ms |
| new locked packages | 0 | 11 |

The dependency delta included `pydantic-ai-slim`, `pydantic-graph`,
`logfire-api`, OpenTelemetry API, alternate HTTP stacks, and pricing metadata.
The experiment exceeded the reviewed 200-line budget without deleting
comparable orchestration.

## Decision

Reject Pydantic Evals as the repository's evaluation runtime and retain the
repository-owned deterministic core.

- Remove the optional dependency group, adapter, tests, temporary CLI command,
  and summarizer after preserving metadata-only experiment evidence.
- Keep Pydantic strict domain models and schemas; this decision is about
  orchestration ownership, not model validation.
- Revisit only if a framework integration deletes comparable generic code
  while preserving byte determinism, fail-closed gates, and transparent case
  semantics.

## Consequences

The repository has one executable orchestration path and no abandoned
framework dependency. Contributors can trace case execution, metrics, reports,
and exit rules without crossing a generic framework boundary. The trade-off is
that generic experiment dashboards and framework plugins require explicit
future adapters instead of being inherited automatically.

## Reopen triggers

- Pydantic Evals offers a materially thinner adapter that replaces, rather than
  duplicates, repository orchestration; or
- the project needs multiple non-healthcare eval suites whose generic lifecycle
  requirements outweigh the measured dependency/import/runtime cost.
