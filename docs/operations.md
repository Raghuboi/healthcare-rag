# Operations

The Python application runs on the host. `docker-compose.yml` runs one
explicitly version-tagged Weaviate service with loopback-only HTTP (`8080`)
and gRPC (`50051`) ports.

## Setup

```bash
cp .env.example .env
uv sync --locked
docker compose up -d --wait
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag doctor --format json
```

`healthcare-rag models prepare` is the only command that downloads the local
FlashRank reranker. Embeddings come from the optional model service. If
it is not healthy, `index --mode auto` builds the same canonical objects without
vectors and verifies a Weaviate BM25 index.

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
| `EMBEDDING_BASE_URL` | unset | optional pinned embedding endpoint; no probe unless selected |
| `RERANKER_BASE_URL` | unset | optional HTTP reranker; prepared local FlashRank is the auto fallback |
| `RERANKER_TIMEOUT_SECONDS` | `14` | bounded client timeout below the 15-second retrieval-stage budget |
| `GENERATION_API_KEY` | unset | optional DeepSeek credential; no provider call without it |
| `GENERATION_BASE_URL` | `https://api.deepseek.com/v1` | DeepSeek's OpenAI-compatible endpoint |
| `GENERATION_MODEL` | `deepseek-v4-flash` | provider-side model id; distinct from the public app model id `healthcare-rag-v1` |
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
- `hybrid` requires the pinned embedding identity and verifies complete,
  finite vectors with the expected dimension.
- `--reset` drops and recreates the collection; ordinary runs upsert
  deterministic UUIDs and prune orphaned objects.
- The manifest is written atomically only after live verification succeeds.

Index exit codes: `0` verified, `1` typed operational failure, `2` usage error,
`130` cancellation.

## Source onboarding

```bash
uv sync --locked --group ingest
uv run healthcare-rag ingest \
  --product luxturna \
  --source data/monographs/luxturna.pdf \
  --output data/chunks/luxturna.json
```

The command writes the canonical chunk envelope and sibling manifest
atomically, preserves page and heading provenance, and refuses an existing
output unless `--force` is supplied. Rebuild the Weaviate index after an
approved source replacement.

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

## Local CLI history

`healthcare-rag chat --session NAME` may persist prior-turn context to a
bounded, gitignored local file (`.local/history/<session>.json`). Persistence
is capped at 10 exchanges / 20 turns of at most 1000 characters each; only
safe factual turns (including non-personal product-disambiguation turns) are
written with UTC timestamps, and urgent, identifying, prompt-extraction, and
personal-medication turns are never written. Sessions are managed with
`healthcare-rag history list` and `healthcare-rag history clear <session>`.
Prior assistant messages are contextual only and are never treated as
monograph evidence.

## Failure recovery

| Failure | Runtime behavior | Recovery |
| --- | --- | --- |
| Weaviate unavailable | factual requests abstain with `retrieval_unavailable`; urgent/refused requests still short-circuit | `docker compose up -d --wait`, then re-index |
| Embedding endpoint unavailable | auto starts/indexes BM25; reference rejects startup | restore endpoint or use auto/lexical |
| External reranker unavailable at startup | auto selects prepared local FlashRank, or no reranker when the cache is absent; both are visible | restore endpoint, prepare FlashRank explicitly, or accept the visible fallback |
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
uv run ruff format --check healthcare_rag tests
uv run ruff check healthcare_rag tests
uv run mypy healthcare_rag
uv run pytest -q
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline
uv run pytest -q tests/mutation
```

The live tier starts Weaviate (`docker compose up -d --wait`), rebuilds and
verifies the index (`uv run healthcare-rag index --mode auto --reset`), runs
the opt-in live integration roster (`WEAVIATE_LIVE_TESTS=1 uv run pytest -q
tests/integration/test_weaviate_live.py
tests/integration/test_resilience_live.py`), starts the loopback HTTP
transport, waits on `/healthz`, and runs the frozen demo rehearsal. Generated
reports and logs are ignored under `artifacts/`.

## Security and privacy

- Never publish the Compose or application ports on `0.0.0.0`.
- `.env` is ignored; no credentials belong in images, Git, diagnostics, or
  reports.
- Weaviate anonymous access is acceptable only because all ports are loopback.
- HTTP and MCP transports are stateless. The interactive CLI may keep a
  bounded, gitignored local history (`.local/history`, at most 10 exchanges /
  20 turns of at most 1000 characters each) of safe factual turns only; urgent,
  identifying, prompt-extraction, and personal-medication turns are never
  written; `healthcare-rag history list|clear` manages sessions. Prior
  assistant messages are never treated as monograph evidence.
- A credential grep over `healthcare_rag/`, `tests/evaluation/`, `docker-compose.yml`,
  and `.env.example` plus the package/privacy tests are release gates.
- Routine `docker compose down --remove-orphans` preserves the Weaviate
  volume.
