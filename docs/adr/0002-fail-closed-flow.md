# 0002: Use one fail-closed sequential application flow

- Status: Accepted
- Date: 2026-08-21

## Context

The inherited speculative orchestrator displayed a preliminary unverified answer and the simpler path fell back to raw output when structuring or validation failed. Concurrent branches made response authority difficult to reason about.

## Decision

`RagApplicationService` is the only production response lifecycle: policy, deterministic routing, retrieval, generation, exact-span citation validation, then rendering. Dependency failures can only lower authority to `abstain`. The CLI renders only the final `AssistantResponse`.

Dependencies are constructor-injected through application-owned protocols. The default conversation store is a no-op. The old orchestrator and fail-open pipeline are removed after baseline evidence is recorded; Git history preserves them for source archaeology.

## Consequences

The new path is easier to test and reason about but gives up speculative latency optimization. We will not claim a latency improvement without measurement. A future bounded recovery query must be justified by evaluation data and preserve the same authority ordering.
