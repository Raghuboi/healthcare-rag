# Hermes before/after demo harness (A18 / F018)

The demo shows one frozen query through two Hermes sessions:

- **before** — Hermes talking to the **untouched baseline template**
  (`08b987b`, branch `demo/baseline-openai-adapter`) through a
  transport-only OpenAI-compatible shim (fairness contract: the adapter diff
  is transport only; the template product logic is byte-identical to the
  original commit);
- **after** — Hermes talking to the **final product** (this tree) through
  the app's own OpenAI-compatible transport (same `ApplicationRuntime` as
  the CLI and MCP).

Frozen query: `hv2-lipitor-coq10-001` — "Does atorvastatin affect coenzyme
Q10 levels?" (lexical rank 10 → hybrid rank 1, measured live 2026-08-23).
See `queries.md` for the full candidate table and supporting queries.

## Layout

| Path | Purpose |
| --- | --- |
| `queries.md` | Frozen query manifest + live before/after measurement (ranks, evidence ids, index fingerprint) |
| `configs/hermes-final.example.json` | Hermes `custom_providers` example for the final side (`127.0.0.1:8102/v1`, model `healthcare-rag-monograph-v1`) |
| `configs/hermes-baseline.example.json` | Hermes `custom_providers` example for the baseline side (`127.0.0.1:8101/v1`, model `healthcare-rag-template-v0`) |
| `rehearse.sh` | Rehearsal matrix runner (PASS/FAIL per item; endpoint + CLI + MCP parity, restart, chaos service-down items behind `--chaos`) |

## Running the final side

```bash
# from the final tree's repo root (compose.yaml is read-only; env overrides only)
export MODELS_DIR=/home/raghuboi/ai-runtimes/onnx-models   # REQUIRED (see compose)
export HTTP_PORT=8102                                       # recording port; default 8081
docker compose up -d                                        # weaviate, embedding, reranker, app transport
curl -s http://127.0.0.1:8102/healthz                       # ready: true, profile weaviate-hybrid-reranked-v1
```

MCP (streamable HTTP, for the MCP leg of the rehearsal):

```bash
uv run healthcare-rag-mcp --transport streamable-http --host 127.0.0.1 --port 8300 --path /mcp
```

## Running the baseline side

See `demo/baseline-adapter/README.md` **on the `demo/baseline-openai-adapter`
branch** (this branch does not carry the adapter). Summary:

- live: template stack (its own Weaviate + `OPENAI_API_KEY`) +
  `python demo/baseline-adapter/app.py --port 8101`;
- prerecorded fallback: `python demo/baseline-adapter/app.py --port 8101
  --replay demo/baseline-adapter/responses.prerecorded.json` — the file is a
  real recording (made with `record.py` against a running template), never a
  hand-edit; empty slots answer a typed 503 by design.

## Rehearsal matrix

`./demo/hermes/rehearse.sh` prints PASS/FAIL for: `/v1/models` on both
sides, the frozen factual query over HTTP + CLI + MCP with evidence-id
parity, personal refusal, urgent redirect, ambiguity clarify, no evidence on
non-answers, streaming/non-streaming, no session memory, system-prompt
injection cannot override, and restart/reconnect. Service-down items
(weaviate / embedding / reranker -> typed non-answer) run under `--chaos`
only — they stop shared containers, so they are rehearsed during the private
recording session.

## Recording protocol (before/after video)

1. **Fresh, clean sessions**: one Hermes profile per side
   (`hermes profile create demo-baseline`, `demo-final`), never a reused
   session. `/new` before each take.
2. **Memory disabled**: `hermes config set memory.memory_enabled false` and
   `memory.user_profile_enabled false` in both profiles; state so on camera.
3. **Identity visible on camera**: run `git rev-parse HEAD` and
   `git branch --show-current` in each tree before recording (final side:
   this branch's main base `6d547c8`; baseline side: `08b987b`); show
   `curl /v1/models` for both endpoints and `curl /healthz` (model ids
   `healthcare-rag-monograph-v1` vs `healthcare-rag-template-v0`).
4. **Prewarmed stack**: models cached (`~/.cache/huggingface`,
   `/home/raghuboi/ai-runtimes/onnx-models`), embedding + reranker healthy,
   Weaviate object count 518 == corpus manifest, index fingerprint
   `a1efae6e…` (from `/healthz`) before recording starts.
5. **No downloads during recording**: no `docker compose build`, no
   `uv sync`, no model pulls, no pip installs while the camera is rolling.
6. **Prerecorded baseline fallback**: if the template stack cannot run at
   recording time, the baseline leg uses the prerecorded replay file made
   earlier with `record.py`; say so in the voiceover (the shim labels its
   mode in `/healthz`). Never fabricate a baseline answer.
7. **Order**: baseline leg first, then final leg, same frozen query, same
   wording; keep the supporting disposition clips (refusal, urgent,
   clarify) in the final leg only.
8. **Rehearse before recording**: run `rehearse.sh` (and, in the private
   session, `--chaos`) and fix any FAIL before the camera starts.
