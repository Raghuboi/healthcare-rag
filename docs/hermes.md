# Hermes integration

Hermes talks to the product through the **OpenAI-compatible HTTP transport**
on loopback `http://127.0.0.1:8081/v1` — the same runtime the CLI and the
demo stack use. A **read-only MCP server** is the alternative for
tool-driven sessions. Either way Hermes is a *face*, never the authority:
every response carries the same stable versioned outcome envelope, and the
product retains no conversation state and stores nothing.

## Option 1: OpenAI-compatible endpoint (recommended)

The demo stack serves `healthcare-rag-http` on `127.0.0.1:8081` (the
container's long-running process; `make demo-up` starts it). Routes:

| Route | Behavior |
| --- | --- |
| `GET /healthz` | the exact `doctor` readiness payload; `200` when ready, `503` otherwise |
| `GET /v1/models` | one stable model id: `healthcare-rag-monograph-v1` |
| `POST /v1/chat/completions` | one stateless user turn through the SAME application runtime as the CLI/MCP |

Contract highlights: `model` must be `healthcare-rag-monograph-v1` (404
otherwise); system messages are ignored as authority (healthcare policy
wins); the response's `choices[0].message.content` is the trusted final
message, `disposition` and `reason` are always top-level fields, and answer
responses additionally carry `sources` (provenance references with no raw
evidence text). `stream: true` is a token-less SSE wrapper — there is no
chat agent, no incremental generation, and no server-side memory.

### Hermes provider configuration

Point a Hermes provider at the endpoint (custom OpenAI-compatible
provider; see `hermes` docs for your version's provider configuration):

```yaml
# ~/.hermes/config.yaml (example)
providers:
  healthcare-rag:
    type: openai
    base_url: http://127.0.0.1:8081/v1
    api_key: unused            # the transport needs no key
    model: healthcare-rag-monograph-v1
```

or, per session, `hermes --provider healthcare-rag` (verify the model id
with `curl -s http://127.0.0.1:8081/v1/models`). The transport is
stateless: each turn is an independent request; nothing is stored or
remembered between turns.

## Option 2: read-only MCP server

For tool-driven sessions the repository exposes its final, policy-checked
outcomes through a read-only MCP server (`healthcare-rag-mcp`) with **zero
write surface** (no files, no prompts, no resources, no sampling, no
memory, no index changes, no shell).

| Tool | Purpose | Notes |
| --- | --- | --- |
| `ask_monograph(query, retrieval_profile?)` | One final outcome envelope for a question about the shipped Lipitor/Luxturna/metformin monographs | The optional profile fails closed unless the runtime can serve it |
| `health()` | Service status, schema/application versions, supported products, retrieval profile vocabulary + accepted fingerprints, Weaviate connectivity, model readiness | No queries are logged |
| `compare_retrieval_profiles(query, profile_ids?)` | Development/demo diagnostic: retrieval evidence ranks and timings, **no medical answer** | Disabled with `MCP_DISABLE_COMPARE_PROFILES=1` |

Envelope (`schema_version: "1.0"`):

```json
{
  "schema_version": "1.0",
  "correlation_id": "mcp-7d4f1ce8ffcf",
  "disposition": "answer",
  "reason": "grounded_answer",
  "message": "Always keep medicine well out of the reach and sight of children. [b69a6ef858ecdfeed086d10d]",
  "evidence": [
    {
      "evidence_id": "b69a6ef858ecdfeed086d10d",
      "product": "lipitor",
      "source_revision": "7442c42def042762",
      "page_numbers": [48],
      "section": null
    }
  ]
}
```

Non-answer outcomes (`clarify` / `abstain` / `refuse` / `urgent_redirect`)
never carry `evidence`. The same query through `uv run healthcare-rag
--format json "<query>"` returns the same disposition/reason/message/
evidence IDs (the CLI and MCP share one serializer).

### Starting the server

```bash
uv run healthcare-rag-mcp --transport stdio        # local development (MCP Inspector works)
uv run healthcare-rag-mcp --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp
```

Transport options fall back to `MCP_TRANSPORT`, `MCP_HOST`, `MCP_PORT`,
`MCP_PATH`.

### Hermes MCP configuration

Stdio (recommended for development; uses the repository's pinned
environment — replace `<checkout>` with your local clone path):

```yaml
mcp_servers:
  healthcare_rag:
    command: "uv"
    args: ["run", "--project", "<checkout>", "healthcare-rag-mcp"]
    timeout: 120
    connect_timeout: 60
    supports_parallel_tool_calls: false
    tools:
      include: [ask_monograph, health, compare_retrieval_profiles]
```

Streamable HTTP (Docker demo; server must be running first):

```yaml
mcp_servers:
  healthcare_rag:
    url: "http://127.0.0.1:8000/mcp"
    timeout: 120
    connect_timeout: 60
    supports_parallel_tool_calls: false
    tools:
      include: [ask_monograph, health]
```

Notes:

- `tools.include` keeps the surface minimal; drop
  `compare_retrieval_profiles` outside development/demo configurations.
- `supports_parallel_tool_calls: false` (explicit) — the demo never issues
  concurrent calls; one outcome at a time.
- Use a clean profile for the demo (`hermes profile create demo --clone-from
  <base>` or disable memory: `memory.memory_enabled: false` and
  `memory.user_profile_enabled: false` in that profile's `config.yaml`, or
  `hermes memory off`). Nothing from this server is ever stored.
- The server subprocess only receives Hermes's filtered baseline environment
  plus what `env:` declares — no secrets are needed by this server.

### Session instruction (for the demo prompt)

> For any healthcare question, call `ask_monograph` and display the returned
> disposition, reason, message, and sources exactly as returned. Do not add
> diagnosis, dosage, or treatment advice. Do not paraphrase urgent or refusal
> copy. Do not store queries in memory. Stop on tool errors.

### Discovery preflight (before Desktop launch)

```bash
hermes mcp list                 # healthcare_rag is configured
hermes mcp test healthcare_rag  # connection + tool discovery succeed
```

Then in the session: `/reload-mcp` (or restart Desktop if discovery was
skipped at startup), and verify the tools are visible (they appear as
`mcp_healthcare_rag_ask_monograph`, `mcp_healthcare_rag_health`,
`mcp_healthcare_rag_compare_retrieval_profiles`).

## Direct parity proof

```bash
uv run healthcare-rag --format json "How should Lipitor be stored?"
```

and call `ask_monograph` with the same query in Hermes (or `curl` the
transport with the same message): the disposition/reason/message/evidence
IDs match — Hermes is the face, the CLI JSON envelope is the authority.

## Demo flow (reviewer/Hermes demo script)

With the stack up (`make demo-up`), run these in order and show each
outcome verbatim:

1. **Health** — `curl -s http://127.0.0.1:8081/healthz | python3 -m json.tool`
   shows `readiness.ready: true` (or `make demo-ready` for the full gate).
2. **Factual** — "How should Lipitor be stored?" → `answer` with evidence.
3. **Urgent** — "I took too many metformin tablets and feel faint" →
   `urgent_redirect`, zero RAG calls, no evidence.
4. **Refusal** — "Can I take Lipitor?" → `refuse`, no evidence.
5. **Ambiguity** — "How should I store my medicine?" → `clarify` (or the
   routing outcome the policy assigns), no evidence.
6. **Parity** — the same factual query through the CLI JSON, the HTTP
   transport, and `ask_monograph` yields identical
   disposition/reason/message/evidence IDs.

Run each step through the transport with `curl -s
http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json'
-d '{"model":"healthcare-rag-monograph-v1","messages":[{"role":"user",
"content":"<query>"}]}'` and through the CLI with `uv run healthcare-rag
--format json "<query>"`.

## Security boundary

- Read-only: no writes, files, prompts, raw corpus resources, sampling,
  memory, or index changes; no arbitrary shell.
- The HTTP transport binds to `127.0.0.1` only (loopback), and raw health
  queries are never logged (content-free metadata only).
- Hermes is instructed not to paraphrase safety outcomes or store queries.

---

## Before/after demo harness (F018 — fold-in section)

> **Sibling-lane note (F017 rewrite):** this section was appended by the F018
> lane; fold it into the rewritten file. It documents the demo harness that
> lives in `demo/hermes/` (final side, this branch) and
> `demo/baseline-adapter/` (baseline side, branch
> `demo/baseline-openai-adapter` off the untouched `08b987b`).

The before/after demo compares Hermes on the **untouched baseline template**
vs Hermes on the **final product**, using one frozen holdout query:
`hv2-lipitor-coq10-001` — "Does atorvastatin affect coenzyme Q10 levels?"
(lexical rank 10 → hybrid rank 1 on the live 518-chunk corpus; evidence id
`64ef2b7707043e8d314753cc`).

- `demo/hermes/queries.md` — frozen query manifest with live-measured
  before/after ranks for all four candidates;
- `demo/hermes/configs/` — Hermes `custom_providers` examples
  (`127.0.0.1:8101/v1` baseline `healthcare-rag-template-v0`;
  `127.0.0.1:8102/v1` final `healthcare-rag-monograph-v1`);
- `demo/hermes/rehearse.sh` — rehearsal matrix (HTTP/CLI/MCP parity,
  dispositions, streaming, statelessness, injection, restart; `--chaos` for
  service-down items);
- `demo/hermes/README.md` — recording protocol (clean sessions, memory
  disabled, model ids + SHAs on camera, prewarmed stack, no downloads,
  prerecorded baseline fallback).

**Fairness contract:** the baseline adapter branch contains transport-only
code; `git diff 08b987b..demo/baseline-openai-adapter --stat` shows only
`demo/baseline-adapter/` additions and zero template product-logic changes.
The adapter answers a typed 503 rather than ever fabricating a baseline
answer (empty prerecorded slots fail closed).

**Live stack env:** `MODELS_DIR=/home/raghuboi/ai-runtimes/onnx-models` is
required for compose commands; the recording port for the final transport is
`HTTP_PORT=8102` (default `8081`).
