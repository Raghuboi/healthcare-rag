# Operations

The operator runbook for the final product: Weaviate in Docker, the Python
application on the host, one `.env` file. Everything binds to `127.0.0.1`
only.

## Prerequisites

- Docker with the Compose plugin.
- `uv` 0.12+ and Python 3.12 (uv can install it).
- A network connection for the one-time model download and dependency sync
  (runtime queries need no network beyond the local stack).

## Setup

```bash
cp .env.example .env                    # edit as needed; .env is git-ignored
uv sync --locked
uv run healthcare-rag models prepare    # ONE-TIME: download the pinned local
                                        # embedding + reranker models
docker compose up -d                    # Weaviate only (persistent volume)
uv run healthcare-rag index sync        # build/reconcile the index (fail-closed)
uv run healthcare-rag doctor --format json
```

`doctor` reports the active profile, corpus and index state, backend
identities, and a derived `readiness.ready`. In `reference` mode, readiness
requires the complete evaluated stack; in `auto` mode, degraded backends are
reported explicitly.

Start the application transport:

```bash
uv run healthcare-rag-http --host 127.0.0.1 --port 8102
```

## Configuration

`.env.example` documents every variable. The important ones:

| Variable | Default | Meaning |
| --- | --- | --- |
| `APP_MODE` | `reference` | `reference` (evaluated stack, never downgrades) or `auto` (best available, visible degradation) |
| `APP_MODEL_ID` | `healthcare-rag-v1` | the public model id served by `/v1/models` |
| `HTTP_HOST` / `HTTP_PORT` | `127.0.0.1` / `8102` | the host application transport |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` or explicit `lexical` compatibility |
| `EMBEDDING_BACKEND` | `local` | `local` (FastEmbed), `openai-compatible`, or `http` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | pinned embedding model id |
| `RERANK_BACKEND` | `local` | `local`, `external`, `external-with-local-fallback`, or `none` |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | pinned reranker model id |
| `GENERATOR` | `openai-compatible` | `openai-compatible` or `extractive` |
| `GENERATION_BASE_URL` / `GENERATION_API_KEY` | — | any OpenAI-compatible generation endpoint (Gemini, OpenAI, local vLLM) |
| `APP_API_KEY` | — | optional access token for the HTTP transport |

Local models cache under `EMBEDDING_CACHE_DIR` / `RERANK_CACHE_DIR`
(default `.cache/models`); after a one-time download the stack is fully
offline for search.

## Docker Compose

Exactly two Compose files:

- **`docker-compose.yml`** — Weaviate only (the template's operating
  strategy): persistent storage, BM25 and supplied-vector search, loopback
  ports `127.0.0.1:8080` (HTTP) and `127.0.0.1:50051` (gRPC), a readiness
  probe, no embedding/reranking/generation/application service and no
  provider credentials.
- **`docker-compose.models.yml`** — optional CPU model HTTP services
  (`embedding-service` on `127.0.0.1:8001`, `reranker-service` on
  `127.0.0.1:8002`) for users who prefer process isolation. Not required for
  the default reviewer path, which uses in-process FastEmbed:

```bash
docker compose -f docker-compose.yml -f docker-compose.models.yml \
  --profile embedding --profile reranking up -d
```

Both files pin images by tag **and** digest (no `latest`); defaults live in
`.env.example`. There is no fixed Compose project name, so the baseline and
final stacks can run side by side (`docker compose -p healthcare-rag-final
up -d`).

## Index

The Weaviate index is a rebuildable index over the canonical corpus — never
a source of truth. The corpus is precomputed and reviewed
(`data/manifest.json`, `data/chunks/*.json`, `data/monographs/*.pdf`; 518
canonical chunks: Lipitor 119, Luxturna 345, metformin 54), packed into the
wheel.

```bash
uv run healthcare-rag index sync          # validate manifest, embed, create/
                                          # reconcile schema, upsert, prune,
                                          # verify count + vector checksum,
                                          # write the index manifest
uv run healthcare-rag index rebuild --yes # explicit destructive re-index
                                          # (required when embedding identity
                                          # changes)
uv run healthcare-rag doctor --format json
```

Behavior by mode:

- **hybrid** — validates the data manifest, embeds documents with the
  configured embedder, creates/recreates the named vector schema when the
  identity changes, upserts by deterministic UUID, prunes stale objects, and
  verifies object count, ordered evidence IDs, and the vector checksum
  against the manifest.
- **lexical** — the same flow without requiring vectors (BM25-capable
  collection), writing a lexical index manifest.

The runtime verifies the pinned index manifest and fails closed on a
missing, stale, or drifted index. No hardcoded counts: every count comes
from `data/manifest.json`.

## Diagnostics

All diagnostics are read-only, emit metadata only, and never log raw
queries, prompts, evidence text, or secrets.

| Command | Purpose | Exit codes |
| --- | --- | --- |
| `uv run healthcare-rag doctor [--format json\|text]` | full health payload: profile, corpus, index, backends, readiness | 0 (health checks gate on the payload, not the code) |
| `uv run healthcare-rag index sync` | build/reconcile/verify the index | 0 prepared / 1 not prepared |
| `uv run healthcare-rag index rebuild --yes` | destructive re-index | 0 / 1 |
| `uv run healthcare-rag service smoke [--format json\|text]` | content-free end-to-end probe through the real runtime | 0 answered / 2 operational failure |

`/healthz` reports the active retrieval mode, embedder backend/identity or
`disabled`, reranker backend/identity and degraded state, generation
backend/model, and Weaviate/index state — no secrets, no content.

## Failure recovery

| Failure | Required behavior | Recovery |
| --- | --- | --- |
| Weaviate unavailable | typed retrieval abstention; no mid-request lexical switch | `docker compose up -d`, `index sync`, re-run `doctor` |
| Embedding API unavailable in `hybrid` | typed retrieval abstention | restore the endpoint, or restart in `auto` mode to resolve lexical at startup |
| Local embedding model missing in `hybrid` | startup error naming `models prepare` and the lexical alternative | `uv run healthcare-rag models prepare` |
| External reranker unavailable | observable local learned fallback (degraded state reported) | restore the endpoint, or confirm `reranker_backend=local-fallback` in diagnostics |
| Local reranker unavailable | startup error or explicit `RERANK_BACKEND=none` | download the model or set `RERANK_BACKEND=none` |
| Generation unavailable | typed generation abstention | fix the key/endpoint, or restart with `GENERATOR=extractive` |
| Exact validation fails | `abstain` | n/a (by design) |
| Index stale/drifted | fail-closed non-ready; queries abstain | `uv run healthcare-rag index sync` (idempotent) |
| Cancellation | propagates to the process boundary | n/a |

Never edit `.env` mid-request: the application resolves backends at startup
and restarting is the only way to change the resolved profile.

## Security stance

- Every published port binds to `127.0.0.1` (loopback only); Weaviate
  anonymous access is enabled only because nothing is reachable beyond the
  local machine. Never publish these ports on `0.0.0.0`.
- No keys are baked into images or the repository; provider keys are read
  from `.env` at runtime.
- The secret scan runs in the release gate.
- No raw query, prompt, evidence, or identifier text is logged; the
  application logs content-free metadata only.
- The product retains no conversation state and persists nothing.

## Wheel and packaging

The wheel includes the canonical corpus, the manifest, and the runtime
safety configuration, so the CLI and offline eval run from a non-editable
install outside the checkout (`make release-check` proves this with a wheel
smoke). Source PDFs remain repository assets; the runtime reads only the
canonical chunks and manifest.
