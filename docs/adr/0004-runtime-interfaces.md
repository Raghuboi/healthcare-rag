# 0004: Runtime interfaces

- Status: Accepted
- Date: 2026-08-24

## Context

CLI, HTTP, and MCP must not become three authorities. The same query must cross
the same policy, retrieval, reranking, generation, validation, and outcome
serialization regardless of interface.

## Decision

One `ApplicationRuntime` owns one `RagApplicationService` and immutable
capability plan.

- CLI: `healthcare-rag ask|doctor|index|serve|eval|models`; JSON ask output is
  the canonical outcome envelope.
- HTTP: `healthcare-rag serve` exposes loopback `/livez`, `/healthz`,
  `/v1/models`, and `/v1/chat/completions` for model `healthcare-rag-monograph-v1`.
  System prompts and tuning fields cannot change product authority.
- MCP: `healthcare-rag-mcp` exposes exactly the read-only `ask_monograph` and
  `health` tools, with no resources, prompts, sampling, shell, files, or writes.

Every interface returns the same disposition, reason, reviewed message, and
source pointers. The application is stateless and retains no conversation.

## Consequences

- Hermes is a face over the product, never another policy engine.
- HTTP streaming is only a transport wrapper around one final outcome; there is
  no incremental unvalidated content.
- Diagnostics expose content-free capabilities and fingerprints, never raw
  queries, prompts, evidence, provider output, or credentials.
