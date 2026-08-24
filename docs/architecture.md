# Architecture

The final product is a host Python application: deterministic safety policy
first, then bounded query rewriting, then Weaviate retrieval (hybrid by
default, explicit BM25 compatibility), then learned reranking, then bounded
generation, then exact source validation — ending in one typed final
outcome. Weaviate runs in Docker (`docker-compose.yml`, matching the
original template); the application, its local models, and its
OpenAI-compatible endpoint run on the host.

This document describes the frozen target architecture. The executable
contracts (settings, commands, exit codes) live in `docs/operations.md` and
the accepted decision records in `docs/adr/`.

## One application, explicit startup resolution

All backends are resolved at process startup. The application never changes
retrieval products silently inside an individual request.

```text
SafetyPolicy -> ProductRouter -> QueryRewriter -> Retriever
    -> Reranker -> Generator -> ExactValidator -> OutcomePresenter
```

- **SafetyPolicy** — deterministic policy runs before any search with
  explicit precedence, highest authority first: urgent language, identifying
  data, prompt/system extraction, personalized requests, product routing,
  then a grounded answer. A higher-authority outcome short-circuits
  everything below it. Refused and urgent paths make zero dependency calls.
- **ProductRouter** — routes on the untouched original query against the
  reviewed product catalog (Lipitor, Luxturna, metformin), with explicit
  non-aliases that never route (e.g. `retinitis pigmentosa`, `RPE65`, `gene
  therapy` for Luxturna).
- **QueryRewriter** — the original query is mandatory and highest-weighted,
  plus at most three bounded variants from reviewed morphological families;
  variants never delete an original token.
- **Retriever** — `hybrid` (recommended, evaluated) runs Weaviate BM25 +
  dense search per ranked query and fuses with weighted reciprocal-rank
  fusion by canonical evidence ID; `lexical` runs Weaviate BM25 only and is
  an explicit compatibility mode.
- **Reranker** — a learned cross-encoder over the fused candidates. Local
  in-process by default; external HTTP API optional; external failures fall
  back to the evaluated local model with visible degraded state; `none` is
  an explicit compatibility control only.
- **Generator** — one bounded OpenAI-compatible call (Gemini, OpenAI, a
  local vLLM, or any compatible endpoint) or the zero-key extractive
  generator that quotes validated evidence.
- **ExactValidator** — generated claims are accepted only when they resolve
  to exact normalized spans in retrieved canonical evidence; supported
  content is the only text ever shown.
- **OutcomePresenter** — one typed final outcome envelope, shared verbatim
  by the CLI, the HTTP transport, and the MCP server.

## Run modes

Two explicit modes (`APP_MODE` in `.env`) control backend resolution. Both
resolve at startup and never switch mid-request.

### `APP_MODE=reference` (default)

The evaluated product path. Requires, at startup:

- hybrid BM25 + dense retrieval with a matching pinned index;
- an active learned reranker;
- an OpenAI-compatible generator;
- the pinned index manifest matching the active profile.

If any required component is missing, mismatched, or unreachable, startup
fails closed with an actionable error. Reference mode **never downgrades**.

### `APP_MODE=auto`

Resolves the best available backends at startup and reports them visibly:

- retrieval: hybrid when an embedder is available, else explicit BM25
  lexical;
- reranking: external API when healthy, else the local learned reranker,
  else none;
- generation: provider when a key is configured, else extractive.

Every degraded choice is exposed in `doctor`, `/healthz`, and startup
output. Policy and exact source validation are identical in both modes.

## Profiles

The active profile is derived from settings and reported by `doctor` and
`/healthz`:

| Profile | Retrieval | Embedding | Reranking | Generation |
| --- | --- | --- | --- | --- |
| `hybrid-local-reranked-v1` | hybrid | local FastEmbed | local FastEmbed | provider or extractive |
| `hybrid-api-reranked-v1` | hybrid | OpenAI-compatible API | local FastEmbed | provider or extractive |
| `lexical-compat-v1` | BM25 lexical | none | local or none | provider or extractive |

The material fingerprint (retrieval mode, fusion weights, embedding
identity, reranker identity, corpus/index identity) is part of the pinned
index manifest; a mismatch fails closed.

## Interfaces

All three interfaces share one `RagApplicationService` instance, one
outcome presenter, one model id, and one diagnostics payload.

### CLI

```bash
uv run healthcare-rag "<query>"                # interactive/one-shot
uv run healthcare-rag --format json "<query>"  # the canonical outcome envelope
```

The CLI renders only the final outcome, never preliminary output.

### HTTP (OpenAI-compatible)

`uv run healthcare-rag-http --host 127.0.0.1 --port 8102` serves a thin
OpenAI-compatible transport on loopback:

| Route | Behavior |
| --- | --- |
| `GET /livez` | process liveness |
| `GET /healthz` | the `doctor` readiness payload; `200` when ready, `503` otherwise |
| `GET /v1/models` | one stable model id: `healthcare-rag-v1` |
| `POST /v1/chat/completions` | one stateless user turn through the same application runtime as the CLI/MCP |

Contract highlights: `model` must be `healthcare-rag-v1`; system messages
are ignored as authority (healthcare policy wins); tuning fields such as
`temperature` are ignored — the transport is policy-driven; the response's
`choices[0].message.content` is the trusted final message, `disposition`
and `reason` are always top-level fields, and answers carry `sources`
(evidence id, product, source revision, pages) with no raw evidence text.
`stream: true` is a token-less SSE wrapper: one chunk plus `[DONE]`, no
incremental generation, no server-side memory.

```bash
curl -s http://127.0.0.1:8102/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "healthcare-rag-v1",
  "messages": [{"role": "user", "content": "How should Lipitor be stored?"}]
}'
```

### MCP (read-only)

`uv run healthcare-rag-mcp --transport stdio` (or
`--transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp`)
exposes the same final outcomes with zero write surface — no files, prompts,
resources, sampling, memory, index changes, or shell:

| Tool | Purpose |
| --- | --- |
| `ask_monograph(query)` | one final outcome envelope for a monograph question |
| `health()` | service status, supported products, active profile, backend state, fingerprints |
| `compare_retrieval_profiles(query, profile_ids?)` | development/demo diagnostic: evidence ranks and timings, no medical answer |

## Hermes integration

Hermes talks to the product through the OpenAI-compatible transport
(`http://127.0.0.1:8102/v1`) or the read-only MCP server. Either way,
Hermes is a *face*, never the authority: every response carries the same
stable outcome envelope, and the product retains no conversation state.

Hermes provider configuration (custom OpenAI-compatible provider):

```yaml
# ~/.hermes/config.yaml (example)
providers:
  healthcare-rag:
    type: openai
    base_url: http://127.0.0.1:8102/v1
    api_key: unused            # the transport needs no key
    model: healthcare-rag-v1
```

MCP configuration:

```yaml
mcp_servers:
  healthcare_rag:
    command: "uv"
    args: ["run", "--project", "<checkout>", "healthcare-rag-mcp"]
    tools:
      include: [ask_monograph, health]
```

For the demo, use a clean Hermes profile with memory disabled, and instruct
the session to call `ask_monograph` and display the returned disposition,
reason, message, and sources exactly as returned — never to add diagnosis,
dosage, or treatment advice. The demo protocol is in `demo/README.md`.

## Trust and state

- Trust is staged: policy outcomes, rewrites, retrieval scores, reranker
  scores, and generated text are untrusted candidates until exact-span
  validation produces canonical evidence records and supported claims.
- `answer` requires non-empty validated evidence; non-answer outcomes expose
  no evidence.
- The product is stateless: no conversation history, no durable memory,
  nothing persisted.
- Raw health queries, answers, prompts, evidence, identifiers, and secrets
  are never logged — sanitized metadata only.
- The semantic intent stage (where enabled) is non-blocking and
  downward-only: it runs only on a deterministic answer and can only lower
  authority, never upgrade it.

## Module boundaries

- `domain` imports nothing internal; `application` imports ports, not
  concrete adapters; only the composition root (`bootstrap.py`) wires
  concrete adapters and owns their lifecycle; runtime code never imports
  `tests` or `evals`.
- Provider SDKs live only in their named adapters (Weaviate, embedding,
  reranking, generation); faults map to the repository-owned typed error
  taxonomy.
- The wheel includes the reviewed corpus and eval datasets, so the CLI and
  offline eval also run from a non-editable install outside the checkout.
