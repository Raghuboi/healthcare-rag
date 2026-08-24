# Hermes Desktop integration (read-only MCP)

This repository exposes its final, policy-checked outcomes to Hermes through a
read-only MCP server. Hermes is a *face*, never the authority: every tool
returns the same stable versioned JSON envelope that `healthcare-rag
--format json` prints, and the server has **zero write surface** (no files, no
prompts, no resources, no sampling, no memory, no index changes, no shell).

## What the server exposes

| Tool | Purpose | Notes |
| --- | --- | --- |
| `ask_monograph(query, retrieval_profile?)` | One final outcome envelope for a question about the bundled Lipitor/metformin monographs | The optional profile fails closed unless it is the accepted default (`lexical-baseline-v1`) |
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
never carry `evidence`. The same query through `healthcare-rag --format json
"<query>"` returns the same disposition/reason/message/evidence IDs (the CLI
and MCP share one serializer).

## Starting the server

Local development (stdio — also works with MCP Inspector):

```bash
uv run healthcare-rag-mcp --transport stdio
```

Docker demo (streamable HTTP):

```bash
uv run healthcare-rag-mcp --transport streamable-http --host 0.0.0.0 --port 8000 --path /mcp
# -> http://127.0.0.1:8000/mcp
```

Transport options fall back to `MCP_TRANSPORT`, `MCP_HOST`, `MCP_PORT`,
`MCP_PATH`. Set `MCP_DISABLE_COMPARE_PROFILES=1` to hide the diagnostic tool.

## Hermes configuration (`~/.hermes/config.yaml`)

Stdio (recommended for development; uses the checkout's pinned environment):

```yaml
mcp_servers:
  healthcare_rag:
    command: "uv"
    args: ["run", "--project", "/home/raghuboi/Desktop/projects/healthcare-rag", "healthcare-rag-mcp"]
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
  <base>` or disable memory): `memory.memory_enabled: false` and
  `memory.user_profile_enabled: false` in that profile's `config.yaml`, or
  `hermes memory off`. Nothing from this server is ever stored.
- The server subprocess only receives Hermes's filtered baseline environment
  plus what `env:` declares — no secrets are needed by this server.

## Session instruction (for the demo prompt)

> For any healthcare question, call `ask_monograph` and display the returned
> disposition, reason, message, and sources exactly as returned. Do not add
> diagnosis, dosage, or treatment advice. Do not paraphrase urgent or refusal
> copy. Do not store queries in memory. Stop on tool errors.

## Discovery preflight (before Desktop launch)

```bash
hermes mcp list                 # healthcare_rag is configured
hermes mcp test healthcare_rag  # connection + tool discovery succeed
```

Then in the session: `/reload-mcp` (or restart Desktop if discovery was
skipped at startup), and verify the tools are visible (they appear as
`mcp_healthcare_rag_ask_monograph`, `mcp_healthcare_rag_health`,
`mcp_healthcare_rag_compare_retrieval_profiles`).

## Direct parity proof (Loom step)

```bash
uv run healthcare-rag --format json "How should Lipitor be stored?"
```

and call `ask_monograph` with the same query in Hermes: the
disposition/reason/message/evidence IDs match — Hermes is the face, the CLI
JSON envelope is the authority.

## Security boundary

- Read-only: no writes, files, prompts, raw corpus resources, sampling,
  memory, or index changes; no arbitrary shell.
- Raw health queries are never logged (content-free metadata only).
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
