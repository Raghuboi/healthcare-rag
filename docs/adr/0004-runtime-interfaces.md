# 0004: Runtime interfaces

- Status: Accepted
- Date: 2026-08-24

## Context

The product must be usable by humans (CLI), by Hermes and other
OpenAI-compatible clients (HTTP), and by tool-driven agents (MCP). Multiple
interfaces are an opportunity for divergence: duplicated safety, retrieval,
or rendering logic across surfaces would let the same query produce
different outcomes depending on the entry point.

## Decision

All interfaces share **one** application runtime (`RagApplicationService`),
one outcome presenter, one diagnostics payload, and one public model id
(`healthcare-rag-v1`):

- **CLI** — `uv run healthcare-rag "<query>"` (one-shot or interactive;
  `--format json` emits the canonical outcome envelope). The CLI renders
  only the final outcome, never preliminary output.
- **HTTP** — `uv run healthcare-rag-http --host 127.0.0.1 --port 8102`
  serves a thin OpenAI-compatible transport on loopback: `GET /livez`,
  `GET /healthz` (the `doctor` payload; `200` when ready, `503` otherwise),
  `GET /v1/models` (one stable model id), and `POST /v1/chat/completions`
  (one stateless user turn). `model` must be `healthcare-rag-v1`; system
  messages are ignored as authority; tuning fields are ignored — the
  transport is policy-driven; `disposition`/`reason` are always top-level;
  answers carry `sources` (evidence id, product, source revision, pages)
  with no raw evidence text; `stream: true` is a token-less SSE wrapper.
- **MCP** — `uv run healthcare-rag-mcp --transport stdio` (or
  streamable-HTTP) exposes `ask_monograph`, `health`, and (development
  only) `compare_retrieval_profiles` with zero write surface.

The transport contract is a facade over the same runtime the CLI and MCP
use: no duplicated safety/retrieval/generation logic. Transport parity is
proven by contract tests that assert identical disposition/reason/message/
evidence-ids across CLI JSON, MCP, and HTTP for the canonical scenarios.

## Consequences

- Hermes is a *face*, never the authority: it consumes the same stable
  outcome envelope and cannot change policy, routing, or support.
- The product is stateless across every interface: each turn is an
  independent request; nothing is stored or remembered between turns.
- The OpenAI-compatible surface is intentionally not tunable: temperature,
  tools, and other provider knobs are ignored because healthcare authority
  must not be adjustable from the client.
- `healthcare-rag-v1` is the only public model id; internal profile ids
  (`hybrid-local-reranked-v1`, `lexical-compat-v1`) are reported by
  `doctor`/`/healthz`, not served as model choices.
