# Operations

The Python application runs on the host. `docker-compose.yml` runs one digest-pinned
Weaviate service with loopback-only HTTP (`8080`) and gRPC (`50051`) ports.

## Setup

```bash
cp .env.example .env
uv sync --locked
uv run healthcare-rag models prepare
docker compose up -d --wait
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag doctor --format json
```

`models prepare` downloads only the small pinned FlashRank reranker. Embeddings
come from an optional OpenAI-compatible HTTP endpoint. If that endpoint is not
healthy, `index --mode auto` builds the same canonical objects without vectors
and verifies a Weaviate BM25 index.

Start the host transport:

```bash
uv run healthcare-rag serve --host 127.0.0.1 --port 8102
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `APP_MODE` | `auto` | `auto` visibly resolves fallbacks; `reference` requires the full pinned path |
| `DATA_DIR` / `DOCS_DIR` | packaged data or `data` / `data/monographs` | canonical source-of-truth paths |
| `WEAVIATE_INDEX_MANIFEST` | unset in code; `.env.example` uses `artifacts/weaviate-index/manifest.json` | verified rebuildable index identity |
| `WEAVIATE_HTTP_URL` / `WEAVIATE_GRPC_URL` | loopback `8080` / `50051` | Weaviate endpoints |
| `EMBEDDING_BASE_URL` | loopback `8001` | optional pinned embedding endpoint |
| `RERANKER_BASE_URL` | unset | optional generic HTTP reranker; local FlashRank is the auto fallback |
| `GENERATION_API_KEY` / `GENERATION_BASE_URL` | unset | optional OpenAI-compatible generation |
| `GENERATION_MODEL` | `gpt-4o-mini` | provider-side model id sent to the compatible endpoint; distinct from the public app model id `healthcare-rag-v1` |
| `FLASHRANK_CACHE_DIR` | provider default; `.env.example` uses `.cache/models/flashrank` | local reranker cache |
| `HTTP_HOST` / `HTTP_PORT` | `127.0.0.1` / `8102` | application transport |

There are exactly two application modes. Backend decisions are resolved once
at startup, never in the middle of a request.

## Index lifecycle

The canonical corpus is `data/manifest.json`, three files under `data/chunks/`,
and three Canadian product monographs under `data/monographs/` (518 chunks:
Lipitor 119, metformin 54, Luxturna 345).

```bash
uv run healthcare-rag index --mode auto
uv run healthcare-rag index --mode lexical --reset
uv run healthcare-rag index --mode hybrid --reset
```

- `auto` performs one bounded embedding probe and fixes the run to hybrid or
  lexical before writes begin.
- `lexical` never contacts the embedding endpoint and verifies canonical
  properties, IDs, product counts, schema, and object count.
- `hybrid` requires the pinned embedding identity and also verifies the live
  vector checksum.
- `--reset` rebuilds the manifest; all modes upsert deterministic UUIDs and
  prune orphaned objects.
- The manifest is written atomically only after live verification succeeds.

Index exit codes: `0` verified, `1` typed operational failure, `2` usage error,
`130` cancellation.

## Diagnostics

```bash
uv run healthcare-rag doctor
uv run healthcare-rag doctor --format json
uv run healthcare-rag models
curl -fsS http://127.0.0.1:8102/healthz
curl -fsS http://127.0.0.1:8102/v1/models
```

The health schema (version 2.1) reports `app_mode`, the public model id
`model_id` (`healthcare-rag-v1`), `ready`, `answer_ready`, the immutable
capability plan, degraded stages/reasons, corpus fingerprint/count, and
content-free checks for index, embedding, reranking, and generation. The
`checks.*.model_id` fields are dependency/provider identities (for example
`checks.generation.model_id` is the configured `GENERATION_MODEL`) — never
the public app model. It never contains a query, prompt, evidence text,
provider output, key, or traceback.

`ready=true` means the configured runtime can start. `answer_ready=true` means
factual retrieval is currently available; safety short-circuits remain usable
when it is false. Reference mode reports not-ready when any required capability
is absent.

## Failure recovery

| Failure | Runtime behavior | Recovery |
| --- | --- | --- |
| Weaviate unavailable | factual requests abstain with `retrieval_unavailable`; urgent/refused requests still short-circuit | `docker compose up -d --wait`, then re-index |
| Embedding endpoint unavailable | auto starts/indexes BM25; reference rejects startup | restore endpoint or use auto/lexical |
| External reranker unavailable at startup | auto selects local FlashRank and reports degradation | restore endpoint or accept visible local fallback |
| Selected reranker fails during a request | typed retrieval abstention; no silent un-reranked result | repair the selected reranker and restart |
| Provider unconfigured | auto uses extractive generation; reference rejects startup | configure provider or use auto |
| Provider fails during request | typed generation abstention | repair endpoint/key and restart |
| Index identity/count/schema drifts | hybrid/reference unavailable | `healthcare-rag index --mode hybrid --reset` |
| Exact citation validation fails | abstain | by design |
| Cancellation | propagates | by design |

Timeout order is enforced at startup: provider/reranker SDK timeout `<` stage
budget `<` total request budget.

## Verification

```bash
make check-fast
make check
make package-smoke
make check-live
make release-check
make audit
```

`make check-live` starts Weaviate, rebuilds and verifies the index, runs the
opt-in live integration roster, starts the loopback HTTP transport, waits on
`/healthz`, and runs the frozen demo rehearsal. Generated reports and logs are
ignored under `artifacts/` and `demo/output/`.

## Security and privacy

- Never publish the Compose or application ports on `0.0.0.0`.
- `.env` is ignored; no credentials belong in images, Git, diagnostics, or
  reports.
- Weaviate anonymous access is acceptable only because all ports are loopback.
- No conversation state is retained and the application persists no query.
- `make secret-scan` and package/privacy tests are release gates.
- Routine `make down` preserves the Weaviate volume.
