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

- CLI: `healthcare-rag ask|chat|doctor|history|index|ingest|serve|models`;
  JSON ask output is the canonical outcome envelope. Evaluation is a
  separate test-owned module (`uv run python -m tests.evaluation`).
- HTTP: `healthcare-rag serve` exposes loopback `/livez`, `/healthz`,
  `/v1/models`, and `/v1/chat/completions` for model `healthcare-rag-v1`.
  System prompts and tuning fields cannot change product authority.
- MCP: `healthcare-rag-mcp` exposes exactly the read-only `ask_monograph` and
  `health` tools, with no resources, prompts, sampling, shell, files, or writes.

Every interface returns the same disposition, reason, reviewed message, and
source pointers. HTTP and MCP transports are stateless and retain no
conversation; the interactive CLI may keep a bounded, gitignored local
history (`.local/history`, at most 10 exchanges / 20 turns of at most 1000
characters each) of safe factual turns only, managed with `healthcare-rag
history list|clear`. Prior assistant messages are never treated as evidence.

## Consequences

- Hermes is a face over the product, never another policy engine.
- HTTP streaming is only a transport wrapper around one final outcome; there is
  no incremental unvalidated content.
- Diagnostics expose content-free capabilities and fingerprints, never raw
  queries, prompts, evidence, provider output, or credentials.
