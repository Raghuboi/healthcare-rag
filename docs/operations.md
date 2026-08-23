# Operations: Docker Compose demo stack

First-class, one-command, pinned, health-checked product stack for the
reviewer and Hermes demo. Everything binds to `127.0.0.1`; all images are
pinned by tag **and** digest; no `:latest` anywhere.

## Quick start

```bash
make demo-up        # CPU stack (default): build app image, pull pinned
                    # images, start, and WAIT for every health check
make demo-index     # verify packaged corpus inside the stack (fail-closed)
make demo-ready     # full fail-closed readiness gate (exit 0 only if all pass)
```

GPU (faster model serving; validated on RTX 3090/4090):

```bash
make demo-up-gpu
```

Optional OpenAI-compatible generation gateway (query rewrite/adjudication;
heavy — ~10 GB image, needs a GPU):

```bash
docker compose --profile model-gateway up -d --wait
```

Stop / full reset:

```bash
make demo-down      # stop, keep named volumes (model cache, weaviate data)
make demo-reset     # stop and delete named volumes
make demo-logs      # tail logs
```

## Topology

| Service | Image (tag@digest) | Host port | Purpose |
| --- | --- | --- | --- |
| `weaviate` | `semitechnologies/weaviate:1.39.0@sha256:7660940e…` | `127.0.0.1:8080` HTTP, `127.0.0.1:50051` gRPC | canonical object/index storage, BM25F + dense + hybrid |
| `embedding-service` | TEI `cpu-1.9.3@sha256:ad950d30…` (GPU: `1.9.3@sha256:536efce2…`) | `127.0.0.1:8001` | `Qwen/Qwen3-Embedding-0.6B` @ `97b0c614…` via Hugging Face TEI |
| `reranker-service` | same TEI image | `127.0.0.1:8002` | `Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04…` via TEI (`--task rerank`) |
| `healthcare-rag-service` | `healthcare-rag:0.2.0` (built from `Dockerfile`) | none (exec-only) | the packaged app wheel; query via `docker compose exec -T healthcare-rag-service healthcare-rag "<query>"` |
| `model-gateway` | `vllm/vllm-openai:v0.27.1` (profile `model-gateway`) | `127.0.0.1:8000` | optional OpenAI-compatible generation endpoint |

All digests were resolved from the registries on 2026-08-23 and are recorded
in `compose.yaml` / `compose.gpu.yaml`; they are the tested pins.

### Why these model choices

- **Embedding — Qwen3-Embedding-0.6B on TEI**: officially supported by TEI
  (README supported-models table) and the decision-doc primary candidate.
  Public model (not gated), 509M params, CPU-capable.
- **Reranker — gte-multilingual-reranker-base on TEI**: TEI's supported
  rerank path is GTE/BGE (Qwen3-Reranker is **not** in TEI's supported list,
  per the decision doc: "Do not assume TEI supports a model because the model
  is supported by Sentence Transformers"). This is the operational
  TEI-supported choice; Qwen3-Reranker evaluation remains open for P008.
- Both revisions are pinned; TEI `--revision` forces the exact HF revision.

### Image pins

| Image | Pin |
| --- | --- |
| Weaviate | `semitechnologies/weaviate:1.39.0@sha256:7660940e14fabb70429d6cd625600147aef8ed8aa576525baa22b4f00a4556b2` |
| TEI CPU | `ghcr.io/huggingface/text-embeddings-inference:cpu-1.9.3@sha256:ad950d30878eceb72aaf32024d26fa2b1d04a75304fa0b4776b49aa1941fea07` |
| TEI CUDA | `ghcr.io/huggingface/text-embeddings-inference:1.9.3@sha256:536efce2a0dc0acd0336d683ef1b81fcf900f76c8fb850e25a6d48a54a97df91` |
| uv builder | `ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1` |
| Python runtime | `python:3.12-slim-bookworm@sha256:a116514e19457bcb7af7efe9c3dd0b9b71e85b317694e7882a1c52aa15a78134` |
| vLLM (optional) | `vllm/vllm-openai:v0.27.1@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967` (digest-pinned; optional service, image not pulled in CI) |

Model revisions: `Qwen/Qwen3-Embedding-0.6B` @
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`,
`Alibaba-NLP/gte-multilingual-reranker-base` @
`8215cf04918ba6f7b6a62bb44238ce2953d8831c`.

## Configuration

`.env.example` documents every variable; copy to `.env` to override.

- `HF_TOKEN` — only needed for gated models (the pinned models are public).
- `WEAVIATE_HTTP_PORT` / `WEAVIATE_GRPC_PORT` / `EMBEDDING_PORT` /
  `RERANKER_PORT` — loopback host ports (defaults 8080/50051/8001/8002).
- `MODEL_GATEWAY_MODEL` — gateway model (default `Qwen/Qwen3-0.6B-Instruct`).

The app container receives the documented service seam variables
(`WEAVIATE_HTTP_URL`, `WEAVIATE_GRPC_URL`, `EMBEDDING_BASE_URL`,
`RERANKER_BASE_URL`, `RETRIEVAL_PROFILE=lexical-baseline-v1`). They are inert
today (`Settings` ignores unknown variables) and become live with P004.

## Readiness order and `demo-ready` gates

Readiness order per architecture/02: embeddings → reranker → Weaviate →
collection/schema → chunks indexed → fingerprint match → app service →
smoke queries.

`make demo-ready` (`scripts/demo/ready.sh`) hard-fails unless **all** pass:

1. all four services running and docker-healthy;
2. embedding `/health` **and** `/info` model_id == pinned model,
   `model_sha` == pinned revision;
3. reranker `/health` **and** `/info` model_id/sha == pinned;
4. Weaviate `/v1/.well-known/ready` **and** `/v1/meta` version == `1.39.0`;
5. packaged corpus prepared inside the app container
   (`healthcare-rag doctor --format json` → `prepared: true` — strict JSON,
   because `doctor` exits 0 even when unprepared);
6. schema verification: any existing class must use `vectorizer=none`
   (bring-your-own-vectors invariant);
7. index reconciliation: Weaviate object counts per class == corpus
   `evidence_count`;
8. one smoke query through the container CLI must return an `ANSWERED`
   disposition.

**Contract for later packets:** collection provisioning, chunk indexing, and
the schema/index fingerprint equality check are owned by **P004**; with no
classes present the script reports the contract state and passes (fresh-stack
parity). The MCP/HTTP health endpoint owned by **P009** will extend gate 1
with an HTTP readiness probe. When the P004 adapter lands, `demo-index`
becomes the reconcile command and `demo-ready` gate 7 becomes a fingerprint
equality check (corpus fingerprint vs Weaviate schema fingerprint).

## Failure rules

- `make demo-up` fails if any health check never turns green
  (`--wait` + `--wait-timeout 600`).
- `demo-ready` exits nonzero on any gate failure; it never prints raw
  queries, answers, evidence, or corpus content.
- `healthcare-rag doctor` fails closed (prepared=false) on missing/stale
  corpus; the container healthcheck gates on the JSON payload, not the exit
  code.
- Weaviate runs with `AUTOSCHEMA_ENABLED=false` and `DEFAULT_VECTORIZER_MODULE=none`:
  no implicit schema, no server-side vectorization.
- Stale/inconsistent index: `make demo-index` reports the mismatch; repair
  with `make demo-reset && make demo-up && make demo-index`.
- First `make demo-up` downloads the two models (≈2.3 GB total) into the
  `model-cache` volume (observed ≈10 min on first boot, 2026-08-23);
  later starts are offline and reach all-healthy in ≈2.5 min.
- Model services run with `--max-batch-tokens 4096` and an 8 GB memory
  limit: the TEI CPU warmup forward pass at 16k batch tokens exceeded 4 GB
  (cgroup OOM, observed during validation) and even spiked past 8 GB at
  16k; 4096 tokens is far above the ~512-token chunks the corpus uses.
- GPU profile uses the same 4096-token cap (float16 on GPU keeps headroom).

## Security stance

- Every published port binds to `127.0.0.1` (loopback only). Weaviate
  anonymous access is enabled **only** because nothing is reachable beyond
  the local machine; never publish these ports on `0.0.0.0`.
- The app image is non-root (uid 10001), contains no secrets, mounts no
  writable source checkout, and carries only the locked venv + packaged
  corpus.
- No keys are baked into images; `HF_TOKEN`/`OPENAI_API_KEY` are read from
  `.env` at runtime if ever needed.

## Environment record (2026-08-23 validation)

Docker 29.5.2, Compose v2.33.0, Linux 7.0.11-arch1-1, CPU x86_64,
NVIDIA RTX 3090 ×2 + RTX 4090 (GPU override validated for config; full GPU
run is a demo-time operation).
