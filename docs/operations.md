# Operations: Docker Compose demo stack runbook

First-class, one-command, pinned, health-checked product stack for the
reviewer and Hermes demo. Everything binds to `127.0.0.1`; all images are
pinned by tag **and** digest; no `:latest` anywhere. Model weights are ONNX
exports (derived artifacts, fingerprinted by sha256) produced once by
`make demo-models` and mounted read-only into the model services — the
stack never downloads models at runtime.

The product has ONE runtime: the semantic Weaviate path (`weaviate-hybrid-v1`
with semantic safety enabled). The lexical BM25 profile exists only as the
eval/benchmark comparison baseline; a Weaviate or embedding outage yields a
typed non-answer, never a fallback.

## Prerequisites

- Docker with the Compose plugin (validated: Docker 29.x, Compose v2.33+).
- `MODELS_DIR` — host directory holding the ONNX embedding export
  (default repo-relative `.artifacts/models`; set it explicitly so
  `make demo-models` and the stack agree). `make demo-ready` hard-fails
  unless `MODELS_DIR/MODEL_FINGERPRINTS.sha256` exists **and** verifies.
- `uv` 0.12+ and Python 3.12 for the host-side commands.

## Quick start

```bash
MODELS_DIR=.artifacts/models make demo-models   # ONE-TIME: export the pinned
                                                # embedding model to ONNX
make demo-up       # CPU stack (default): build app image, pull pinned
                   # images, start, and WAIT for every health check
make demo-index    # verify packaged corpus inside the stack + build /
                   # reconcile / health the Weaviate index (fail-closed)
make demo-ready    # full fail-closed readiness gate (exit 0 only if all pass)
```

GPU (faster model serving; validated config on RTX 3090/4090):

```bash
make demo-up-gpu
```

Optional OpenAI-compatible generation gateway (query rewrite/adjudication
demos only; heavy — ~10 GB image, needs a GPU):

```bash
docker compose --profile model-gateway up -d --wait
```

Stop / full reset:

```bash
make demo-down      # stop, keep named volumes (weaviate data)
make demo-reset     # stop and delete named volumes (full reset)
make demo-logs      # tail logs
```

## Topology

| Service | Image (tag@digest) | Host port | Purpose |
| --- | --- | --- | --- |
| `weaviate` | `semitechnologies/weaviate:1.39.0@sha256:7660940e…` | `127.0.0.1:8080` HTTP, `127.0.0.1:50051` gRPC | canonical object/index storage, BM25F + dense + hybrid |
| `embedding-service` | TEI `cpu-1.9.3@sha256:ad950d30…` (GPU: `1.9.3@sha256:536efce2…`) | `127.0.0.1:8001` | `Qwen/Qwen3-Embedding-0.6B` ONNX export (from `c54f2e6e…`), mounted read-only from `MODELS_DIR` |
| `reranker-service` | same TEI image | `127.0.0.1:8002` | `Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04…` via TEI (downloaded once into `model-cache`); measured-but-inert stage |
| `healthcare-rag-service` | `healthcare-rag:0.2.0` (built from `Dockerfile`) | `127.0.0.1:8081` | the packaged app wheel serving the long-running OpenAI-compatible transport; one-shot CLI via `docker compose exec` |
| `model-gateway` | `vllm/vllm-openai:v0.27.1` (profile `model-gateway`) | `127.0.0.1:8000` | optional OpenAI-compatible generation endpoint |

Full digests are recorded in `compose.yaml` / `compose.gpu.yaml`; they are
the tested pins. Model revisions: embedding source
`Qwen/Qwen3-Embedding-0.6B` @ `c54f2e6e…` (→ ONNX export); reranker
`Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04…`.

Why ONNX: TEI 1.9.3's ORT backend requires ONNX weights and the pinned
embedding model ships safetensors only, so `make demo-models` converts the
pinned HF revision once on the host with `optimum-cli` (the same tool TEI's
docs point to for air-gapped deployments). The export is reproducible from
the pinned revision; the artifact is derived, not committed. The reranker
is a TEI-supported cross-encoder and needs no export. TEI `/rerank`
accepts `{"query": ..., "texts": [...], "top_n": ...}` (the field is
`texts`); the app adapter maps its `documents` contract onto it.

## Configuration

`.env.example` documents every variable; copy to `.env` to override.

- `MODELS_DIR` — host directory holding the ONNX exports (default
  `.artifacts/models`); mounted read-only into the embedding service.
- `HF_TOKEN` — only needed for gated models (the pinned models are public).
- `WEAVIATE_HTTP_PORT` / `WEAVIATE_GRPC_PORT` / `EMBEDDING_PORT` /
  `RERANKER_PORT` / `HTTP_PORT` — loopback host ports (defaults
  8080/50051/8001/8002/8081).
- `MODEL_GATEWAY_MODEL` — gateway model (default `Qwen/Qwen3-0.6B-Instruct`).

The app container receives the semantic seam variables
(`WEAVIATE_HTTP_URL`, `WEAVIATE_GRPC_URL`, `EMBEDDING_BASE_URL`,
`RERANKER_BASE_URL`) pointing at the compose service DNS names, plus
`SEMANTIC_SAFETY_ENABLED=true` and `SAFETY_EXAMPLES_PATH` (the reviewed
route bank, mounted read-only). There is deliberately no
`RETRIEVAL_PROFILE` override in the container: the semantic profile is the
Settings default and the product never switches profiles.

## Network and volume design

- One compose project (`healthcare-rag-demo`) with a single default bridge
  network; services reach each other by service name
  (`weaviate:8080`, `embedding-service:80`, `reranker-service:80`).
- The network intentionally keeps internet egress: the optional model
  gateway downloads its model from huggingface.co at first boot (TEI
  services are fully offline: `HF_HUB_OFFLINE=1` + local ONNX mounts; the
  reranker downloads its pinned revision once into `model-cache`).
- Every published port binds to `127.0.0.1` only (loopback). Nothing is
  reachable beyond the local machine; never publish these ports on
  `0.0.0.0`.
- Named volumes: `weaviate-data` (Weaviate object store, survives
  `demo-down`). The optional model gateway uses the `model-cache` volume.
- App service is non-root (uid 10001), mounts no source checkout, and
  carries only the locked venv + packaged corpus.

## Readiness order and `demo-ready` gates

Readiness order: embeddings → reranker → Weaviate → collection/schema →
chunks indexed → fingerprint match → app service → smoke queries.
`compose.yaml` encodes the ordering with real health endpoints and
`depends_on: condition: service_healthy` — there are **no fixed sleeps**
anywhere in the stack:

- `embedding-service` / `reranker-service` healthcheck: `curl /health`
  (TEI serves only after the pinned model is loaded).
- `weaviate` healthcheck: `wget --spider /v1/.well-known/ready`.
- `healthcare-rag-service` healthcheck: `app-healthcheck.sh` — gates on the
  `doctor` JSON payload's derived `readiness.ready` for the semantic
  profile, not the exit code (`doctor` exits 0 even when unprepared).

`make demo-ready` (`scripts/demo/ready.sh`) hard-fails unless **all** pass:

1. all four services running and docker-healthy;
2. embedding `/health` **and** `/info` model_id == `/models/qwen3-embedding`,
   and the ONNX artifact fingerprint (`MODEL_FINGERPRINTS.sha256`) verifies
   with `sha256sum -c`;
3. reranker `/health` **and** `/info` model_id ==
   `Alibaba-NLP/gte-multilingual-reranker-base` with the pinned revision
   `8215cf04…`;
4. Weaviate `/v1/.well-known/ready` **and** `/v1/meta` version == `1.39.0`;
5. the in-container `healthcare-rag doctor --format json` payload confirms
   the ONE product runtime: active profile == `weaviate-hybrid-v1` (the
   Settings default), semantic safety enabled, corpus prepared;
6. the same doctor payload confirms the live semantic stack: Weaviate
   connected, collection schema matches the canonical schema (schema
   fingerprint equality), object count == corpus manifest count (518), and
   the embedding + reranker service identities match their pins;
7. three smoke queries through the container CLI on the semantic path:
   factual → `ANSWER`, personal → `REFUSE`, urgent → `URGENT_REDIRECT`.

There is no "empty schema acceptable" branch: an unprovisioned collection is
a hard failure (`make demo-index` provisions/reconciles it).

`demo-ready` prints human-readable progress and, as its final line, one
compact machine-readable proof document prefixed `demo-ready-proof: `
(extract with `./scripts/demo/ready.sh | sed -n 's/^demo-ready-proof: //p'`):

```json
{
  "schema_version": "1.0",
  "status": "ok",
  "profile": "weaviate-hybrid-v1",
  "semantic_safety_enabled": true,
  "prepared": true,
  "evidence_count": 518,
  "object_count": 518,
  "corpus_fingerprint": "<sha256>",
  "profile_fingerprint": "<sha256>",
  "index_fingerprint": "<sha256>",
  "weaviate": {"connected": true, "schema_matches": true, "counts_match": true},
  "embedding_service": true,
  "embedding_model_id": "/models/qwen3-embedding",
  "reranker_service": true,
  "reranker_model_id": "Alibaba-NLP/gte-multilingual-reranker-base",
  "smoke": {"factual": "answer", "personal": "refuse", "urgent": "urgent_redirect"}
}
```

The proof document is the same versioned health payload the `/healthz`
endpoint serves plus the smoke verdicts.

## Weaviate index

The Weaviate stack is a **rebuildable index over the canonical evidence
corpus** — never a source of truth. One collection (`MonographEvidence`)
holds the 518 canonical chunks (lipitor 119 + luxturna 345 + metformin 54)
with caller-supplied vectors (no automatic vectorizer), a deterministic
product filter, and stable object identity.

### Collection schema

| Aspect | Value |
| --- | --- |
| Collection | `MonographEvidence` |
| Named vector | `monograph` (HNSW, cosine), **no vectorizer** — the app computes vectors |
| Properties | `evidence_id`, `product`, `source_sha256`, `source_revision`, `page` (int), `page_numbers` (text[]), `heading_path`, `section`, `chunk_text`, `contextualized` |
| BM25F fields | `contextualized` + `heading_path` (uniform weights) |
| Schema hash | SHA-256 over the canonical definition (any schema change is fingerprint-visible) |

Object identity is a deterministic **UUIDv5** of the canonical evidence ID,
so re-indexing the same corpus always upserts the same UUIDs (idempotent).

### Index manifest

`index build` writes a deterministic manifest (default
`artifacts/weaviate-index/manifest.json`, git-ignored) carrying the corpus
fingerprint, the index fingerprint, the schema hash, the ordered evidence
IDs, per-product counts, the pinned embedding identity
(Qwen/Qwen3-Embedding-0.6B @ `c54f2e6e…`, dim 1024, normalized), the
**vector checksum** (SHA-256 over concatenated float32 vectors in canonical
order), and a self-fingerprint. `index reconcile` re-embeds the corpus and
fails unless the freshly produced vectors match the manifest checksum
(model drift is never silently absorbed), then creates/validates the
schema, upserts by UUID, prunes non-canonical objects, and verifies count +
checksum + per-product parity.

### Operator commands

Host (loopback dev endpoints):

```bash
uv run python -m healthcare_rag.ingestion.cli index manifest   # deterministic pre-build view
uv run python -m healthcare_rag.ingestion.cli index build      # embed 518 chunks, write manifest
uv run python -m healthcare_rag.ingestion.cli index reconcile --manifest artifacts/weaviate-index/manifest.json
uv run python -m healthcare_rag.ingestion.cli index health --manifest artifacts/weaviate-index/manifest.json
```

Inside the app container:

```bash
docker compose exec -T healthcare-rag-service \
  python -m healthcare_rag.ingestion.cli index reconcile --manifest artifacts/weaviate-index/manifest.json
```

`make demo-index` runs the full pipeline: the corpus/schema check, then
`index build` + `index reconcile` + `index health` (fail-closed; the health
snapshot must report `ready: true`).

Environment variables (host defaults shown; the container overrides them):
`WEAVIATE_HTTP_URL` (`http://127.0.0.1:8080`), `WEAVIATE_GRPC_URL`
(`127.0.0.1:50051`), `EMBEDDING_BASE_URL` (`http://127.0.0.1:8001`),
`WEAVIATE_INDEX_MANIFEST` (required for pinned-index identity in the
runtime), `DATA_DIR` / `DOCS_DIR` (checkout `corpus/` and `corpus/sources/`).

## Diagnostics: doctor, index, service smoke, compare

All diagnostics are read-only, never touch the network beyond the bounded
fail-soft readiness probes, and emit metadata only — no raw queries,
prompts, evidence text, secrets, provider responses, or stack traces ever
cross the process boundary.

| Command | Purpose | Exit codes |
| --- | --- | --- |
| `healthcare-rag doctor [--format json\|text]` | full health payload: profile, corpus, index, model, service, readiness | always 0 (healthchecks gate on the JSON payload, not the code) |
| `healthcare-rag index status [--format json\|text]` | index state; JSON is the same versioned payload as `doctor` | 0 |
| `healthcare-rag index reconcile [--format json\|text]` | fail-closed verify of the packaged index | 0 prepared / 1 not prepared |
| `healthcare-rag service smoke [--format json\|text]` | content-free end-to-end probe through the real runtime (disposition, reason, timing) | 0 answered / 2 operational failure |
| `python -m evals.cli compare-query-planning --output artifacts/evals/query-planning` | original-only vs rewritten BM25 ablation over the frozen dev + holdout datasets (`make compare-query-planning`) | 0 / 2 |

The health payload (`schema_version: "1.0"`) reports the active profile
from Settings (never a literal), `semantic_safety_enabled`, profile/corpus/
index fingerprints, per-product counts, the truthful live semantic-stack
state (`weaviate.connected`, `schema_matches`, `counts_match`,
embedding/reranker service identities — bounded fail-soft probes, never
raise), model readiness, and the derived `readiness.ready`. For the
semantic profile, `readiness.ready` is true only when the corpus is
prepared **and** the live stack passes. A Weaviate outage yields an
explicit `index.status: "unprepared"` and `readiness.ready: false` — never
a lexical fallback. Selecting an unimplemented profile fails closed with a
content-free error (exit 2).

## OpenAI-compatible transport

The product serves a thin OpenAI-compatible application transport on
loopback port **8081** (`HTTP_HOST`/`HTTP_PORT` override; compose publishes
`127.0.0.1:${HTTP_PORT:-8081}:8081`). It is the container's long-running
process (`command: ["healthcare-rag-http", "--host", "0.0.0.0"]` — the
server binds inside the container; the loopback boundary is the host port
publish). The MCP server (`healthcare-rag-mcp`) remains available for
stdio/streamable-HTTP local development, and one-shot CLI queries run via
`docker compose exec -T healthcare-rag-service healthcare-rag "<query>"`.

| Route | Behavior |
| --- | --- |
| `GET /healthz` | the exact `doctor` readiness payload; `200` when `readiness.ready` is true, `503` otherwise |
| `GET /v1/models` | one stable model id: `healthcare-rag-monograph-v1` |
| `POST /v1/chat/completions` | one stateless user turn through the SAME application runtime as the CLI/MCP (no duplicated safety/retrieval/generation logic) |

`POST /v1/chat/completions`: `model` must be `healthcare-rag-monograph-v1`
(404 otherwise); unknown fields (`temperature`, `max_tokens`, tools, ...)
are ignored — the transport is policy-driven, not tunable; system messages
are ignored as authority; empty/overlong user content is rejected (400,
same 4,000-character bound as the CLI). The response's
`choices[0].message.content` is the trusted final message;
`disposition`/`reason` are always top-level (a non-answer is never mistaken
for an answer); answers carry `sources` (evidence id, product, source
revision, pages) with **no raw evidence text**. `stream: true` is a
token-less SSE wrapper (one chunk + `[DONE]`): no chat agent, no
incremental generation, no server-side memory. Errors are content-safe JSON
(`{"error": {"message", "type", "param", "code"}}`).

```bash
curl -s http://127.0.0.1:8081/healthz | python3 -m json.tool
curl -s http://127.0.0.1:8081/v1/models
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "healthcare-rag-monograph-v1",
  "messages": [{"role": "user", "content": "How should Lipitor be stored?"}]
}'
```

Transport parity is proven by `tests/contract/test_http_parity.py`: the six
canonical scenarios (answer ×2, clarify, abstain, urgent_redirect, refuse)
produce identical disposition/reason/message/evidence-ids through CLI JSON,
MCP, and HTTP.

## Failure recovery

- **`make demo-up` fails** on any health check that never turns green
  (`--wait` + `--wait-timeout 1200`). Check `make demo-logs`; the failing
  service's healthcheck message names the gate.
- **Stale/inconsistent index** — `make demo-index` reports the mismatch;
  repair with `make demo-reset && make demo-up && make demo-index`
  (reconcile is idempotent; unchanged corpus bytes re-run as a no-op).
- **ONNX artifacts missing/tampered** — `demo-ready` fails on
  `MODEL_FINGERPRINTS.sha256` verification; repair with `make demo-models`.
- **Weaviate down** — the app reports `index.status: "unprepared"` and
  `readiness.ready: false`; queries abstain with a stable reason code
  (`WeaviateUnavailableError` → `RetrievalUnavailable`). Recovery:
  `docker compose up -d --wait weaviate`, then `make demo-index`, then
  `make demo-ready`.
- **Embedding service down** — same failure contract (typed non-answer);
  recovery: `docker compose up -d --wait embedding-service`, then
  `make demo-ready`. With `EMBEDDING_SERVICE_URL` configured, the semantic
  safety stage degrades to the lowest authority (abstain) — it never
  answers.
- **Reranker service down** — the runtime does not compose the rerank
  stage, so queries still answer; `demo-ready` still gates its health.
  Recovery: `docker compose up -d --wait reranker-service`.
- **App container unhealthy** — `docker compose logs healthcare-rag-service`;
  check `doctor` payload stages (`prepared`, `index.status`, `model.status`);
  restart with `docker compose restart healthcare-rag-service`.
- **Wrong dimension / malformed objects** — every embedded vector is
  checked for exact dimension (1024), finiteness, and unit norm; malformed
  hits and non-finite scores raise typed errors before any arithmetic.
- **Cancellation** — typed `IndexCancelledError` between batches (CLI exit
  code 1; SIGINT exits 130); `asyncio.CancelledError` propagates from the
  query path untouched.
- **No raw-query persistence** — only canonical corpus text is embedded and
  stored; user queries are never written anywhere.

## Cold-operator walkthrough

A maintainer with no prior context diagnoses a stale index and a service
outage from this runbook + `doctor` output alone.

### Stale index

```bash
docker compose exec -T healthcare-rag-service healthcare-rag doctor --format json
docker compose exec -T healthcare-rag-service healthcare-rag index status
docker compose exec -T healthcare-rag-service healthcare-rag index reconcile
```

Expected on a stale/missing corpus: `prepared: false`,
`index.status: "unprepared"`, `readiness.ready: false`, and
`index reconcile` exits 1. Repair: `make demo-reset && make demo-up && make
demo-index` (or reinstall the wheel for a local install), then re-run
`index reconcile` until it exits 0.

### Service outage

```bash
docker compose exec -T healthcare-rag-service healthcare-rag service smoke --format json
docker compose exec -T healthcare-rag-service healthcare-rag doctor --format json
```

Expected on a broken runtime: `service smoke` exits 2 with a content-free
error, and `doctor` shows the failing stage. A healthy runtime reports
`readiness.ready: true` and the smoke probe returns the disposition of the
canned probe.

## Measured evidence (2026-08-23 validation)

Hardware: AMD/Intel x86_64, 4× NVIDIA (RTX 3090 ×3 + RTX 4090), Docker
29.5.2, Compose v2.33.0, Linux 7.0.11-arch1-1.

CPU profile (TEI `cpu-1.9.3`, float32, ONNX embedding + gte reranker) —
warm service, measured on the live stack:

| Call | min | median | max |
| --- | --- | --- | --- |
| `POST /embed` (1 query × batch 4, 1024-dim) | 0.143 s | 0.186 s | 0.268 s |
| `POST /rerank` (1 query × 12 docs, top_n=6) | 1.802 s | 1.997 s | 2.454 s |
| app CLI smoke query (container exec) | 0.606 s | 0.678 s | 0.709 s |

Notes: the ONNX embedding path loads with **no runtime download**; rerank
latency scales with document count; the embedding container RSS stays high
(4.6 GiB) — the 8 GiB limit is required. The GPU profile (TEI CUDA 1.9.3,
float16, safetensors) serves the pinned revision directly (the CUDA image
has no ONNX backend) and matches the CPU profile (cosine sim ≥ 0.9999).

## Security stance

- Every published port binds to `127.0.0.1` (loopback only). Weaviate
  anonymous access is enabled **only** because nothing is reachable beyond
  the local machine; never publish these ports on `0.0.0.0`.
- The app image is non-root (uid 10001), contains no secrets, mounts no
  writable source checkout, and carries only the locked venv + packaged
  corpus.
- No keys are baked into images; `HF_TOKEN`/`OPENAI_API_KEY` are read from
  `.env` at runtime if ever needed.
- `scripts/check_secrets.py` runs in the release gate; no secrets are
  present in compose, Dockerfile, or demo scripts.
- No raw query/evidence text is logged: the app logs content-free metadata,
  `demo-ready` prints dispositions and fingerprints only.

## Evaluation tiers (pointer)

- **Offline tier** (runs everywhere): `make check` — tests, the BM25 eval
  suite, the query-planning comparison, baseline verification, secret scan,
  mutation probes. Datasets are the product evidence; see
  `docs/evaluation.md` for the dataset inventory, fingerprint gate, and
  blind-holdout rules.
- **Live tier** (stack up): `uv run python -m evals.cli run --backend
  semantic`, `scripts/compare_hybrid_vs_lexical.py`,
  `scripts/measure_rerank.py`, `scripts/measure_semantic_safety.py` — the
  measured promotion evidence and the rerank ablation are recorded in
  `docs/evaluation.md`.

## Corpus and onboarding note

The corpus is a **precomputed canonical set** — reviewed Docling-derived
chunks (parser `docling-2`, chunker `hybrid-1`, 512-token target /
64-token overlap) committed under `corpus/` and force-included into the
wheel. There is no runtime document-parsing pipeline. Adding a monograph is
a reviewed onboarding contract, documented in
`docs/onboarding-monograph.md`; `healthcare-rag-migrate-chunks` migrates
legacy chunk arrays into the canonical envelope and regenerates the
manifest transactionally.
