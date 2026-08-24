# Operations: Docker Compose demo stack

First-class, one-command, pinned, health-checked product stack for the
reviewer and Hermes demo. Everything binds to `127.0.0.1`; all images are
pinned by tag **and** digest; no `:latest` anywhere; model weights are ONNX
exports (derived artifacts, fingerprinted by sha256) produced once by
`make demo-models` and mounted read-only into the model services — the stack
never downloads models at runtime.

## Quick start

```bash
make demo-models   # ONE-TIME: export the pinned models to ONNX (see below)
make demo-up       # CPU stack (default): build app image, pull pinned
                   # images, start, and WAIT for every health check
make demo-index    # verify packaged corpus inside the stack (fail-closed)
make demo-ready    # full fail-closed readiness gate (exit 0 only if all pass)
```

GPU (faster model serving; validated config on RTX 3090/4090):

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
make demo-down      # stop, keep named volumes (weaviate data)
make demo-reset     # stop and delete named volumes
make demo-logs      # tail logs
```

## Why ONNX exports (`make demo-models`)

TEI 1.9.3's ORT backend requires ONNX weights. `Qwen/Qwen3-Embedding-0.6B`
ships safetensors only, so the embedding service cannot download and serve it
directly on the pinned image (observed 2026-08-23). The F005 design converts
the pinned HF revision to ONNX once, on the host, with `optimum-cli` (the
same tool TEI's docs point to for air-gapped deployments):

```bash
make demo-models   # exports into $(MODELS_DIR) (default
                   # /home/raghuboi/ai-runtimes/onnx-models)
```

`demo-models` runs:

```text
uvx --from 'optimum[exporters]==1.25.0' --with 'transformers==4.51.3' \
    --with 'sentence-transformers<6' --with 'onnxscript' --with 'onnx' \
    --with 'onnxruntime' optimum-cli export onnx \
    --model Qwen/Qwen3-Embedding-0.6B --revision c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \
    --task feature-extraction  $MODELS_DIR/qwen3-embedding-0.6b-onnx
sha256sum $MODELS_DIR/qwen3-embedding-0.6b-onnx/model.onnx \
          > $MODELS_DIR/MODEL_FINGERPRINTS.sha256
```

- The ONNX artifact is **derived, not committed**; the image stays
  digest-pinned and the export is reproducible from the pinned revision.
- `demo-ready` fails unless `MODEL_FINGERPRINTS.sha256` exists **and**
  verifies (`sha256sum -c`) against the on-disk export.
- Cold-clone reproducibility: run `make demo-models` once, then `make demo-up`.
- The embedding revision `c54f2e6e…` is byte-identical to current main
  (`97b0c614…`) in all 12 model files (verified via HF LFS oids), so the
  export is reproducible from either pin.
- The reranker (`gte-multilingual-reranker-base`) needs no export: it is a
  TEI-supported cross-encoder, downloaded once at first boot from its pinned
  revision into the `model-cache` volume.

## Topology

| Service | Image (tag@digest) | Host port | Purpose |
| --- | --- | --- | --- |
| `weaviate` | `semitechnologies/weaviate:1.39.0@sha256:7660940e…` | `127.0.0.1:8080` HTTP, `127.0.0.1:50051` gRPC | canonical object/index storage, BM25F + dense + hybrid |
| `embedding-service` | TEI `cpu-1.9.3@sha256:ad950d30…` (GPU: `1.9.3@sha256:536efce2…`) | `127.0.0.1:8001` | `Qwen/Qwen3-Embedding-0.6B` ONNX export (from `c54f2e6e…`), mounted read-only from `MODELS_DIR` |
| `reranker-service` | same TEI image | `127.0.0.1:8002` | `Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04…` via TEI (downloaded once into `model-cache`) |
| `healthcare-rag-service` | `healthcare-rag:0.2.0` (built from `Dockerfile`) | none (exec-only) | the packaged app wheel; query via `docker compose exec -T healthcare-rag-service healthcare-rag "<query>"` |
| `model-gateway` | `vllm/vllm-openai:v0.27.1` (profile `model-gateway`) | `127.0.0.1:8000` | optional OpenAI-compatible generation endpoint |

All digests were resolved from the registries on 2026-08-23 and are recorded
in `compose.yaml` / `compose.gpu.yaml`; they are the tested pins.

## Compatibility matrix (F005 spike, 2026-08-23)

| Component | Pin | Verified |
| --- | --- | --- |
| Weaviate server | `semitechnologies/weaviate:1.39.0@sha256:7660940e14fabb70429d6cd625600147aef8ed8aa576525baa22b4f00a4556b2` | registry digest resolved; live `/v1/meta` version `1.39.0`; HTTP+gRPC ready |
| Weaviate client | `weaviate-client==4.23.0` (in `pyproject.toml` + `uv.lock`) | connected to live server 1.39.0 over HTTP **and** gRPC (`is_ready`, `get_meta`, collection list) — client v4 ↔ server 1.39 compatible |
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` @ `c54f2e6e80b2d7b7de06f51cec4959f6b3e03418` → ONNX export (derived) | revision exists on HF; byte-identical (all 12 files, LFS oids) to current main `97b0c614…` (README-only diff); exported with `optimum[exporters]==1.25.0` + `transformers==4.51.3` + `sentence-transformers<6` (`--task feature-extraction`); served by TEI 1.9.3; `/embed` returns 1024-dim vectors |
| Reranker model | `Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04918ba6f7b6a62bb44238ce2953d8831c` (current main) | served by TEI 1.9.3 (downloaded at first boot); `/rerank` returns finite scores + original indices |
| Embedding/reranker serving | TEI CPU `ghcr.io/huggingface/text-embeddings-inference:cpu-1.9.3@sha256:ad950d30…`; CUDA `1.9.3@sha256:536efce2…` | both digests resolved; CUDA image pulled (8.17 GB) and CPU image live |
| Model export tool | `optimum[exporters]==1.25.0` + `transformers==4.51.3` + `sentence-transformers<6` via `uvx` (`make demo-models`) | pinned in the Makefile target |
| MCP SDK | `mcp==2.0.0` (**decision only** — F011 owns the MCP server code and will add it to the lockfile) | PyPI latest 2.0.0, requires-python `>=3.10` (OK on 3.12); not added to `pyproject.toml` in F005 |
| Python runtime | `python:3.12-slim-bookworm@sha256:a116514e…` | registry digest resolved; image present locally |
| uv builder | `ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844…` | registry digest resolved; image present locally |
| vLLM gateway (optional) | `vllm/vllm-openai:v0.27.1@sha256:0a51ea5b…` | registry digest resolved; image not pulled in CI (optional profile) |

### Reranker choice note (Qwen3-Reranker-0.6B)

`Qwen/Qwen3-Reranker-0.6B` is **not** servable by the pinned TEI 1.9.3 image
from safetensors: TEI issue #643 ("classifier model type is not supported for
Qwen3") is still open and the support PRs (#835, #886) are not merged
(verified 2026-08-23). The F005 decision keeps the **operationally supported
TEI reranker** `gte-multilingual-reranker-base` (a TEI-supported
cross-encoder, downloaded once at first boot from its pinned revision) and
keeps **one** pinned serving image family (TEI 1.9.3) for both model services
so the CPU profile stays correct on reviewer hardware without a second
heavyweight runtime. The endpoint contract (`query` + `documents` + `top_n`,
finite scores + original indices) is what the app adapter implements; TEI's
wire field is `texts` (see below). Qwen3-Reranker evaluation remains open for
F010's bake-off; if selected there, its serving image and the endpoint
contract change together and this table must be re-validated.

### TEI endpoint contract note

TEI `/rerank` accepts `{"query": ..., "texts": [...], "top_n": ...}` —
the field is `texts`, **not** `documents` (verified live: `documents` → 422,
`texts` → 200). The app-facing contract may keep `documents`; the adapter
maps it to TEI's `texts`. TEI `/embed` accepts `{"inputs": [...]}`.

### Why these model choices

- **Embedding — Qwen3-Embedding-0.6B on TEI (ONNX)**: the decision-doc
  primary candidate; public model (not gated), 509M params, CPU-capable,
  1024 dims; served via ONNX export for TEI 1.9.3 compatibility.
- **Reranker — gte-multilingual-reranker-base on TEI**: the operationally
  supported TEI reranker (Qwen3-Reranker is not servable on TEI 1.9.3; see
  note above). Qwen3-Reranker evaluation remains open for F010's bake-off.
- The embedding source revision is pinned exactly and the ONNX export is
  fingerprinted by sha256 (`MODEL_FINGERPRINTS.sha256`) and verified by
  `demo-ready`; the reranker revision is pinned in compose and verified via
  TEI `/info` model_sha.

### Image pins

| Image | Pin |
| --- | --- |
| Weaviate | `semitechnologies/weaviate:1.39.0@sha256:7660940e14fabb70429d6cd625600147aef8ed8aa576525baa22b4f00a4556b2` |
| TEI CPU | `ghcr.io/huggingface/text-embeddings-inference:cpu-1.9.3@sha256:ad950d30878eceb72aaf32024d26fa2b1d04a75304fa0b4776b49aa1941fea07` |
| TEI CUDA | `ghcr.io/huggingface/text-embeddings-inference:1.9.3@sha256:536efce2a0dc0acd0336d683ef1b81fcf900f76c8fb850e25a6d48a54a97df91` |
| uv builder | `ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1` |
| Python runtime | `python:3.12-slim-bookworm@sha256:a116514e19457bcb7af7efe9c3dd0b9b71e85b317694e7882a1c52aa15a78134` |
| vLLM (optional) | `vllm/vllm-openai:v0.27.1@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967` (digest-pinned; optional service, image not pulled in CI) |

Model revisions: embedding source `Qwen/Qwen3-Embedding-0.6B` @
`c54f2e6e80b2d7b7de06f51cec4959f6b3e03418` (→ ONNX export);
reranker `Alibaba-NLP/gte-multilingual-reranker-base` @
`8215cf04918ba6f7b6a62bb44238ce2953d8831c`.

## Configuration

`.env.example` documents every variable; copy to `.env` to override.

- `MODELS_DIR` — host directory holding the ONNX exports (default
  `/home/raghuboi/ai-runtimes/onnx-models`); mounted read-only into the
  embedding/reranker services.
- `HF_TOKEN` — only needed for gated models or gated `make demo-models`
  exports (the pinned Qwen3 models are public).
- `WEAVIATE_HTTP_PORT` / `WEAVIATE_GRPC_PORT` / `EMBEDDING_PORT` /
  `RERANKER_PORT` — loopback host ports (defaults 8080/50051/8001/8002).
- `MODEL_GATEWAY_MODEL` — gateway model (default `Qwen/Qwen3-0.6B-Instruct`).

The app container receives the documented service seam variables
(`WEAVIATE_HTTP_URL`, `WEAVIATE_GRPC_URL`, `EMBEDDING_BASE_URL`,
`RERANKER_BASE_URL`, `RETRIEVAL_PROFILE=lexical-baseline-v1`). They are inert
today (`Settings` ignores unknown variables) and become live with F006/F009.

## Network and volume design

- One compose project (`healthcare-rag-demo`) with a single default bridge
  network; services reach each other by service name
  (`weaviate:8080`, `embedding-service:80`, `reranker-service:80`).
- The network intentionally keeps internet egress: the optional model
  gateway downloads its model from huggingface.co at first boot (TEI services
  are fully offline: `HF_HUB_OFFLINE=1` + local ONNX mounts).
- Every published port binds to `127.0.0.1` only (loopback). Nothing is
  reachable beyond the local machine; never publish these ports on `0.0.0.0`.
- Named volumes: `weaviate-data` (Weaviate object store, survives
  `demo-down`). The TEI services mount no volumes — model weights come from
  the read-only `MODELS_DIR` host mounts; the optional model gateway uses the
  `model-cache` volume for its HF download.
- App service is non-root (uid 10001), mounts no source checkout, and has no
  published ports (exec-only).

## Readiness order and `demo-ready` gates

Readiness order per architecture/02: embeddings → reranker → Weaviate →
collection/schema → chunks indexed → fingerprint match → app service →
smoke queries.

`compose.yaml` encodes the ordering with real health endpoints and
`depends_on: condition: service_healthy` — there are **no fixed sleeps**
anywhere in the stack:

- `embedding-service` / `reranker-service` healthcheck: `curl /health`
  (TEI serves only after the pinned model is loaded).
- `weaviate` healthcheck: `wget --spider /v1/.well-known/ready`.
- `healthcare-rag-service` healthcheck: `app-healthcheck.sh` (gates on the
  `doctor` JSON payload `prepared: true`, not the exit code).
- The app `depends_on` weaviate + embedding-service + reranker-service with
  `condition: service_healthy`, so the semantic stack is healthy before the
  app starts.

`make demo-ready` (`scripts/demo/ready.sh`) hard-fails unless **all** pass:

1. all four services running and docker-healthy;
2. embedding `/health` **and** `/info` model_id == `/models/qwen3-embedding`,
   and the ONNX artifact fingerprint (`MODEL_FINGERPRINTS.sha256` produced by
   `make demo-models`) verifies with `sha256sum -c`;
3. reranker `/health` **and** `/info` model_id == `/models/qwen3-reranker`
   (fingerprint covered by gate 2's `sha256sum -c` over both artifacts);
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
the schema/index fingerprint equality check landed in **F006** (the
`healthcare-rag index` operator commands below; `make demo-index` now runs
the reconcile pipeline). `demo-ready` gate 7 (count equality) and the
fingerprint-equality extension are owned by **F009**. The MCP/HTTP health
endpoint owned by **F011** will extend gate 1 with an HTTP readiness probe.

## Failure rules

- `make demo-up` fails if any health check never turns green
  (`--wait` + `--wait-timeout 1200`).
- `demo-ready` exits nonzero on any gate failure; it never prints raw
  queries, answers, evidence, or corpus content.
- `demo-ready` fails if the ONNX artifacts are missing or tampered
  (`MODEL_FINGERPRINTS.sha256` must verify; repair with `make demo-models`).
- `healthcare-rag doctor` fails closed (prepared=false) on missing/stale
  corpus; the container healthcheck gates on the JSON payload, not the exit
  code.
- Weaviate runs with `AUTOSCHEMA_ENABLED=false` and `DEFAULT_VECTORIZER_MODULE=none`:
  no implicit schema, no server-side vectorization.
- Stale/inconsistent index: `make demo-index` reports the mismatch; repair
  with `make demo-reset && make demo-up && make demo-index`.
- The TEI services are fully offline (`HF_HUB_OFFLINE=1`, local ONNX mounts):
  no runtime model downloads, no HF token needed. The optional model gateway
  downloads its model at first boot into the `model-cache` volume
  (observed ≈10 min on first boot for the old two-model download, 2026-08-23);
  later starts reach all-healthy in ≈2.5 min.
- Model services run with `--max-batch-tokens 4096` and an 8 GB memory
  limit: the TEI CPU warmup forward pass at 16k batch tokens exceeded 4 GB
  (cgroup OOM, observed during validation) and even spiked past 8 GB at
  16k; 4096 tokens is far above the ~512-token chunks the corpus uses.
- GPU profile uses the same 4096-token cap (float16 on GPU keeps headroom).

## Measured evidence (F005, 2026-08-23)

Hardware: AMD/Intel x86_64, 4× NVIDIA (0/1/3 = RTX 3090, 2 = RTX 4090),
Docker 29.5.2, Compose v2.33.0, Linux 7.0.11-arch1-1.

CPU profile (TEI `cpu-1.9.3`, float32, ONNX embedding + gte reranker) — warm
service, measured on the live stack:

| Call | min | median | max |
| --- | --- | --- | --- |
| `POST /embed` (1 query × batch 4, 1024-dim) | 0.143 s | 0.186 s | 0.268 s |
| `POST /rerank` (1 query × 12 docs, top_n=6) | 1.802 s | 1.997 s | 2.454 s |
| app CLI smoke query (container exec) | 0.606 s | 0.678 s | 0.709 s |

Container RAM/CPU (idle-ish, `docker stats`):

| Container | RAM | CPU |
| --- | --- | --- |
| weaviate | 33 MiB / 2 GiB | 0.04 % |
| embedding-service (ONNX) | 4.6 GiB / 8 GiB | 0.09 % |
| reranker-service (gte) | 475 MiB / 8 GiB | 0.29 % |
| healthcare-rag-service | 48 MiB / 512 MiB | 0.00 % |

Notes:
- The ONNX embedding path is ~4× faster than the earlier safetensors attempt
  (0.19 s vs 0.77 s single call) and loads with **no runtime download**.
- Rerank latency scales with document count (0.52 s for 3 docs, ~2 s for 12).
- Embedding container RSS stays high (4.6 GiB) — the 8 GiB limit is required.

GPU profile (TEI CUDA `1.9.3`, float16, safetensors via Candle) — verified on
GPU 2 (RTX 4090, 2.3 GiB free VRAM at test time) on 2026-08-23:

| Call | Latency | Notes |
| --- | --- | --- |
| `POST /embed` (1 query, 1024-dim, fp16) | 0.271 s | cosine sim vs CPU fp32 = 0.999996 (same weights) |

The GPU profile serves the **safetensors** revision (not the ONNX export): the
TEI CUDA image has no ORT/ONNX backend, so the ONNX artifact used by the CPU
profile cannot load on GPU (verified 2026-08-23: "Could not start a suitable
backend"). The CUDA image downloads the pinned safetensors revision once at
first boot into the `model-cache` volume. Outputs match the CPU profile
(cosine sim ≥ 0.9999); the only differences are dtype (float16 vs float32)
and the one-time first-boot download.

Host GPU reality: the four GPUs are occupied by a llama-server tensor-split
across all devices (free VRAM at spike time: GPU0 114 MiB, GPU1 1158 MiB,
GPU2 2344 MiB, GPU3 1086 MiB). A single 0.6B fp16 model fits on GPU 2
(verified above), but two model services cannot both fit concurrently with
llama-server, so a full `demo-up-gpu` run may need to stop that process first
on this host. `compose.gpu.yaml` is digest-pinned, config-validated, and uses
the same model pins and health contract as the CPU profile.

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
- No raw query/evidence text is logged: the app logs content-free metadata
  (architecture/02), `demo-ready` prints dispositions and fingerprints only.

## Diagnostics: doctor, index, service smoke, compare

All diagnostics are read-only, never touch the network, and emit metadata
only — no raw queries, prompts, evidence text, secrets, provider responses,
or stack traces ever cross the process boundary.

### Commands

| Command | Purpose | Exit codes |
| --- | --- | --- |
| `healthcare-rag doctor [--format json\|text]` | full health payload: profile, corpus, index, model, service, readiness | always 0 (healthchecks gate on the JSON payload, not the code) |
| `healthcare-rag index status [--format json\|text]` | local index state; JSON is the same versioned payload as `doctor` | 0 |
| `healthcare-rag index reconcile [--format json\|text]` | fail-closed verify of the packaged index | 0 prepared / 1 not prepared |
| `healthcare-rag service smoke [--format json\|text]` | content-free end-to-end probe through the real runtime (disposition, reason, timing) | 0 answered / 2 operational failure |
| `python -m evals.cli compare-query-planning --output artifacts/evals/query-planning` | original-only vs planned BM25 ablation over the frozen dev + holdout datasets (the accepted compare contract; `make compare-query-planning`) | 0 / 2 |

`index status` and `doctor` share one serializer (`healthcare_rag.cli.health`):
for the lexical runtime the index state is fully determined by the packaged
corpus, so there is deliberately no second payload shape. Reranked
comparison output is a documented extension point of the eval compare
contract and lands with the reranking adapter (F010 bake-off); nothing in
the current surface changes when it does.

### Health schema (`schema_version: "1.0"`)

The payload mirrors the final outcome-envelope convention: a string
`schema_version` (`"1.0"`), strict validation (unknown fields, wrong types,
and wrong versions are rejected — see `parse_health_payload`), and an
exhaustive field list. The pre-F016 payload used an integer `schema_version:
1`; nothing consumed it, and it is replaced by the versioned string.

| Field | Meaning | Source |
| --- | --- | --- |
| `schema_version` | health wire contract version (`"1.0"`) | constant, mirrors envelope |
| `profile` | **active retrieval profile id** | `Settings().retrieval_profile` — never a literal; a future default-profile change is reported automatically |
| `profile_fingerprint` | digest of every material profile setting | `Settings().build_retrieval_profile().fingerprint` |
| `profile_query_planning_mode` | active planning stage (`none`/`section`/`full`) | `Settings().query_planning` |
| `profile_note` | fixed, reviewed context string | constant |
| `prepared` / `corpus_present` / `corpus_fingerprint` / `evidence_count` / `product_chunk_counts` | legacy flat corpus contract (demo scripts + wheel smoke depend on these exact keys) | packaged corpus manifest + index |
| `index_fingerprint` | index-construction digest | manifest |
| `service` | name, application version, envelope schema version, status | `importlib.metadata` + envelope constant |
| `products` | per-product `chunk_count`, `source_revision`, `source_sha256` | corpus manifest (no text) |
| `index` | backend (`local-bm25`), status, and the truthful Weaviate state for this build (`connected: false`, `object_count: null`, fixed note) | build truth |
| `model` | generator kind and readiness (`ready`/`configured`/`unconfigured`) | `Settings().generator`; credentials never reported |
| `readiness` | derived stage checks (corpus/index/model) and the `ready` verdict | derived |

The active profile is reported from Settings at runtime: today
`RETRIEVAL_PROFILE=lexical-baseline-v1` (the only profile with an adapter).
Selecting an unimplemented vocabulary profile fails closed with a
content-free error (exit 2) — diagnostics never silently fall back to a
different profile. A missing or stale corpus degrades the corpus/index
stages (`prepared: false`, `readiness.ready: false`) while profile and model
stay truthful.

### CLI/MCP parity

`healthcare-rag doctor` (CLI) and the MCP `health()` tool are two faces of
the same authority and are proven to agree in
`tests/contract/test_cli_mcp_parity.py::TestHealthParity`: active profile
label, `schema_version`, application version, product scope, model
readiness, and the truthful Weaviate absence. The CLI side reads the active
profile from Settings; the MCP adapter reports the composition-root-owned
accepted profile. When the runtime default profile changes, the CLI doctor
reports it automatically and the parity test is the tripwire that forces
the MCP adapter (wired by the adapter wave) to follow.

### Privacy guarantees (verified by `tests/contract/test_diagnostics_privacy.py`)

- The health payload key set is an exhaustive whitelist pinned by test; the
  strict schema has no field that could carry corpus text, queries,
  prompts, or provider responses.
- `service smoke` emits disposition, reason, and timing only — never the
  probe query, its answer text, or evidence.
- Secrets never appear: with `GENERATOR=openai` + `OPENAI_API_KEY` set, the
  model section reports `configured` and the credential value never
  serializes.
- Errors are content-free: invalid configuration prints the clean per-field
  message; unexpected defects log the exception type only and print one
  generic line. No tracebacks, no pydantic dumps, no input values.

## Cold-operator walkthrough

A maintainer with no prior context diagnoses a stale index and a service
outage from `docs/operations.md` + `doctor` output alone.

### Stale index (lexical runtime)

```bash
healthcare-rag doctor --format json     # corpus/index stage is the verdict
healthcare-rag index status             # focused index view
healthcare-rag index reconcile          # exit 0 only when prepared
```

Expected on a stale/missing corpus: `prepared: false`,
`index.status: "unprepared"`, `readiness.ready: false`, and
`index reconcile` exits 1. Repair path (from the Failure rules below):
re-sync the packaged corpus (`make demo-reset && make demo-up && make
demo-index` for the container stack; reinstall the wheel for a local
install) and re-run `healthcare-rag index reconcile` until it exits 0.

### Service outage

```bash
healthcare-rag service smoke --format json   # end-to-end through the real runtime
healthcare-rag doctor --format json          # which stage is failing
```

Expected on a broken runtime: `service smoke` exits 2 with a content-free
error, and `doctor` shows the failing stage (`prepared: false` for a missing
corpus; `model.status: "unconfigured"` for a missing `OPENAI_API_KEY` with
`GENERATOR=openai`; exit 2 with a content-free message for an unimplemented
`RETRIEVAL_PROFILE`). A healthy runtime reports `readiness.ready: true` and
the smoke probe returns the disposition of the canned probe. The same
diagnostics run inside the demo container:
`docker compose exec -T healthcare-rag-service healthcare-rag doctor
--format json`.

## Environment record (2026-08-23 validation)

Docker 29.5.2, Compose v2.33.0, Linux 7.0.11-arch1-1, CPU x86_64,
NVIDIA RTX 3090 ×3 + RTX 4090 (GPU override validated for config; full GPU
run is a demo-time operation — see measured evidence above).

## Weaviate index (F006)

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
| BM25F fields | `contextualized` + `heading_path` (uniform weights; weaviate-client 4.23 exposes property names only) |
| Schema hash | `72c7e9031a3afb81ef737cc98fb916bb1ab0dc7aa495431fa39dc779fd276377` (SHA-256 over the canonical definition; any schema change is fingerprint-visible) |

Object identity is a deterministic **UUIDv5** of the canonical evidence ID
(the 24-hex chunk ID): `uuid5(e343b17a-4589-579b-a6f9-9fc75ba8a7c3,
evidence_id)`. The evidence ID is retained as the `evidence_id` property on
every object and in every result, so re-indexing the same corpus always
upserts the same UUIDs (idempotent) and parity is verifiable both ways.

### Index manifest

`index build` writes a deterministic manifest (default
`artifacts/weaviate-index/manifest.json`, git-ignored) carrying the corpus
fingerprint, the lexical index fingerprint, the schema hash, the ordered
evidence IDs, per-product counts, the pinned embedding identity
(Qwen/Qwen3-Embedding-0.6B @ `c54f2e6e…`, dim 1024, observed pooling
`last_token`, normalized, no instruction, embedded field `contextualized`),
the **vector checksum** (SHA-256 over concatenated float32 vectors in
canonical order), and a self-fingerprint. `index reconcile` re-embeds the
corpus and fails unless the freshly produced vectors match the manifest
checksum (model drift is never silently absorbed), then creates/validates
the schema, upserts by UUID, prunes objects whose evidence IDs (or UUIDs)
are not canonical, and verifies count + checksum + per-product parity.

### Operator commands

Host (loopback dev endpoints; the compose stack publishes
`127.0.0.1:8080/50051/8001`):

```bash
uv run python -m healthcare_rag.ingestion.cli index manifest   # deterministic pre-build view
uv run python -m healthcare_rag.ingestion.cli index build      # embed 518 chunks, write manifest
uv run python -m healthcare_rag.ingestion.cli index reconcile --manifest artifacts/weaviate-index/manifest.json
uv run python -m healthcare_rag.ingestion.cli index health --manifest artifacts/weaviate-index/manifest.json
```

Inside the app container (the compose service env points the same commands
at the service DNS names `weaviate:8080` / `embedding-service:80`):

```bash
docker compose exec -T healthcare-rag-service \
  python -m healthcare_rag.ingestion.cli index reconcile --manifest artifacts/weaviate-index/manifest.json
```

Environment variables (host defaults shown; the container overrides them):

- `WEAVIATE_HTTP_URL` (default `http://127.0.0.1:8080`)
- `WEAVIATE_GRPC_URL` (default `127.0.0.1:50051`)
- `EMBEDDING_BASE_URL` (default `http://127.0.0.1:8001`)
- `DATA_DIR` / `DOCS_DIR` (defaults: checkout `corpus/` and `corpus/sources/`)

`make demo-index` now runs the full pipeline: the F005 corpus check, then
`index build` + `index reconcile` + `index health` (fail-closed; the health
snapshot must report `ready: true`). Repair a drifted/tampered index with
`make demo-reset && make demo-up && make demo-index`.

### Runtime wiring (retrieval profiles and semantic safety)

The runtime builds its retriever through the retrieval profile seam
(`RETRIEVAL_PROFILE` → `Settings.build_retrieval_profile` →
`ApplicationRuntime.start`). The product default is the semantic profile
with semantic safety enabled; the lexical profile remains the comparison
baseline and the explicit-degradation path:

- `weaviate-hybrid-reranked-v1` — **the default**: one hybrid
  (BM25F + dense) Weaviate search per ranked query (original mandatory and
  highest weighted, then the same bounded lexical variants), fused with the
  same weighted RRF by evidence ID. Requires the live stack (Weaviate,
  embedding service) and the pinned index manifest.
- `lexical-baseline-v1` — the accepted planned-BM25 runtime (original query
  plus bounded lexical variants, weighted RRF). Pure local, no services;
  select it explicitly for comparison or when the semantic stack is
  unavailable (explicit degradation, never silent fallback).

Environment variables for the semantic profile (host defaults shown; the
container overrides the endpoints with the service DNS names):

- `WEAVIATE_HTTP_URL` (default `http://127.0.0.1:8080`)
- `WEAVIATE_GRPC_URL` (default `127.0.0.1:50051`)
- `EMBEDDING_BASE_URL` (default `http://127.0.0.1:8001`)
- `WEAVIATE_INDEX_MANIFEST` — required for pinned-index identity: the
  manifest produced by `index build`. The runtime verifies it
  (schema + internal consistency + corpus-fingerprint cross-check) and
  fails closed when it is missing or stale. Without it, the expected object
  count derives from the canonical corpus (still fail-closed on count
  mismatch, but the run/index identity is not pinned).
- Profile tuning (dev-tuned, locked by promotion evidence): `HYBRID_ALPHA`
  (0 = sparse only, 1 = dense only), `HYBRID_VECTOR_THRESHOLD` (minimum
  bounded score a candidate needs to survive into fusion),
  `HYBRID_CANDIDATE_DEPTH`, `HYBRID_RRF_K`, `HYBRID_VARIANT_WEIGHT`,
  `BM25F_PROPERTIES` (comma-separated property names; the field-boost set).

Semantic safety (`SEMANTIC_SAFETY_ENABLED=true`): the runtime builds the
composite policy — deterministic first, the semantic classifier runs ONLY on
a deterministic answer and can only lower authority (urgent redirect /
refuse / abstain), never upgrade. It requires a pinned classifier identity
(`SEMANTIC_CLASSIFIER_MODEL`, `SEMANTIC_CLASSIFIER_REVISION`) and the
reviewed route bank (`configs/safety/examples-dev.yaml` in the checkout;
`SAFETY_EXAMPLES_PATH` in packaged runtimes). With the flag off, the
deterministic-only policy is used unchanged.

### Measured promotion evidence (hybrid vs lexical)

Measured with `scripts/compare_hybrid_vs_lexical.py` on the frozen datasets
(dev `retrieval-dev.yaml`, holdout v1, blind holdout v2) against the live
stack; profile `weaviate-hybrid-reranked-v1` fingerprint
`9183f5bdc7d68b9f…`, index manifest fingerprint `ba44e840ef9bd964…`
(recorded per-run in `artifacts/evals/hybrid-compare-final/`):

| dataset (cases) | metric | lexical | hybrid | delta |
| --- | --- | --- | --- | --- |
| dev (16) | hit@1 / MRR / nDCG@5 | 0.625 / 0.765 / 0.823 | 0.813 / 0.896 / 0.923 | +0.19 / +0.13 / +0.10 |
| dev (16) | critical misses / targets | 0 / 15 | 0 / 15 | 0 / 0 |
| holdout v1 (6) | hit@1 / MRR / nDCG@5 | 0.000 / 0.200 / 0.253 | 0.333 / 0.437 / 0.481 | +0.33 / +0.24 / +0.23 |
| holdout v1 (6) | critical misses / targets | 3 / 3 | 2 / 4 | −1 / +1 |
| holdout v2 (23) | hit@1 / MRR / nDCG@5 | 0.348 / 0.444 / 0.459 | 0.522 / 0.653 / 0.703 | +0.17 / +0.21 / +0.24 |
| holdout v2 (23) | critical misses / targets | 10 / 13 | 3 / 20 | −7 / +7 |

Decision: **promote hybrid** — independent semantic gain on both holdouts
(strict aggregate gains on hit@1/hit@3/hit@5/MRR/nDCG@5), zero per-case
critical-evidence regressions on all three datasets, zero previously passing
case regressions, dev hard gates pass. Warm latency (measured, not a veto):
hybrid median 77-280 ms/query (1 embedding call + 1 hybrid search per
ranking call; 1-4 ranking calls per query) vs lexical 1-2 ms — the semantic
runtime exceeds the 25 ms/query comparison budget by design (network +
embedding); the lexical profile remains the explicit low-latency path.

### Failure contracts (fail closed)

- **Service unavailable / auth-status** — SDK and HTTP failures map to typed
  errors (`WeaviateUnavailableError`, `WeaviateAuthError`) at the adapter
  boundary; the query path maps everything to `RetrievalUnavailable` so the
  app abstains with a stable reason code.
- **Stale schema / index** — a live collection whose minimal schema hash
  differs, or whose object count disagrees with the manifest, is never
  served: the adapter's `open()` raises, and `reconcile` refuses.
- **Wrong dimension / malformed objects** — every embedded vector is checked
  for exact dimension (1024), finiteness, and unit norm; malformed hits and
  non-finite scores raise typed errors before any arithmetic.
- **Cancellation** — typed `IndexCancelledError` between batches (CLI exit
  code 1; SIGINT exits 130), and `asyncio.CancelledError` propagates from
  the query path untouched.
- **No raw-query persistence** — only canonical corpus text is embedded and
  stored; user queries are never written anywhere.

## Stage-specific resilience and explicit degradation (F015)

Every semantic-stack failure is enumerated, typed, and bounded. There is no
silent fallback anywhere: a degraded stage either abstains with a stable
reason code or serves the documented degraded profile **only when an
operator selects it explicitly** (`RETRIEVAL_PROFILE=lexical-baseline-v1`).
Safety failure never answers.

### Failure matrix

| Stage | Failure | Typed error | Runtime behavior |
| --- | --- | --- | --- |
| Semantic safety | classifier/embedding service down (when `EMBEDDING_SERVICE_URL` configured) | `SemanticSafetyUnavailable` (application) | Never answers: abstain `insufficient_evidence` before any retrieval/generation call. The pinned local encoder is hermetic and cannot fail. |
| Query rewriter | provider unavailable/timed out/invalid output | `RewriterUnavailableError` / `RewriterTimedOutError` / `RewriterOutputInvalidError` (adapter-owned) | Explicit deterministic fallback (`FallbackQueryRewriter`), never partial variants; not composed by the current runtime. |
| Embeddings | service unreachable / 5xx / malformed response | `EmbeddingServiceError` / `EmbeddingDimensionError` (ingestion) → `EmbeddingUnavailable` at the port | Bounded jittered retries (transient only; a dimension mismatch is never retried), then abstain `retrieval_unavailable`. |
| Weaviate | connection refused / 5xx / auth | `WeaviateUnavailableError` / `WeaviateAuthError` → `RetrievalUnavailable` at the port | Bounded jittered retries on transient failures only, then abstain `retrieval_unavailable`. |
| Weaviate | stale/mismatched index (count, schema, fingerprint) | `WeaviateSchemaError` / `StaleIndexError` at open/startup | Runtime fails closed before serving any query; `StaleIndexUnavailable` at the port for a detected stale index. |
| Reranker | provider failure (adapter contract; not composed yet) | `RerankUnavailable` | Abstain `retrieval_unavailable`; never a silently un-reranked answer. |
| Generation | provider unavailable / timeout / rate limit / auth | `GenerationUnavailable` / `GenerationTimedOut` / `GenerationRateLimited` / `ProviderAuthenticationError` | Abstain `generation_unavailable`. |
| Generation | invalid model output | `ModelOutputInvalid` | Abstain `invalid_model_output`; validation never runs. |
| Validation | unsupported claims / failed exact-span check | none (pure) | Abstain `invalid_citation`; an answer is only shown with canonical evidence and exact citations. |
| MCP | runtime failure mid-tool-call | typed errors from the service | Tool returns the abstained envelope; cancellation propagates to the client. |
| Total budget | request exceeds `request_budget_seconds` | stage-mapped (`RetrievalUnavailable` / `GenerationTimedOut` / safety) | Abstain with the truthful stage reason; no unbounded waits. |
| Cancellation | client/process cancellation | `asyncio.CancelledError` | Always propagates to the process/request boundary; never converted into an abstain. |

### Budgets and retries

`configs/retrieval/degradation.yaml` (loaded at startup by the composition
root; packaged runtimes set `DEGRADATION_CONFIG`) owns every bounded number:

- `request_budget_seconds` (default 90.0) — one `asyncio.timeout` around the
  whole request in `RagApplicationService`. Per-call timeouts and retry
  chains can never stack into an unbounded wait; expiry abstains with the
  reason of the stage in flight.
- `retry.max_attempts` (3), `base_delay_seconds` (0.2), `max_delay_seconds`
  (1.0) — bounded jittered backoff for **idempotent transient failures
  only** (embedding service and Weaviate connection/5xx on the read path).
  Schema, auth, malformed-output, and stale-index failures are never
  retried. The config is validated strictly and fails closed on an invalid
  file; the built-in defaults match the file exactly.
- `degraded_profile` (`lexical-baseline-v1`) — the declared explicit
  degradation profile; a typo fails closed at load time.

A new settings knob (e.g. `WEAVIATE_REQUEST_BUDGET_SECONDS`) was deliberately
NOT added: `settings.py` is frozen for this wave and the degradation config
is the reviewed home of these numbers.

### Diagnostics: profile and degraded stages

The versioned health payload (`schema_version: "1.0"`, additive extension)
now carries a `degradation` block:

| Field | Meaning | Source |
| --- | --- | --- |
| `degradation.profile` | the active retrieval profile (same as top-level `profile`) | `Settings().retrieval_profile` |
| `degradation.degraded_stages` | stages the ACTIVE runtime depends on whose bounded live probe failed (`weaviate`, `embedding`, `semantic_safety`) | fail-soft `GET /health` + Weaviate readiness probes (2 s timeout, never raise) |
| `degradation.note` | fixed, reviewed context string | constant |

The semantic-safety stage is reported degraded only when
`EMBEDDING_SERVICE_URL` is configured and that service is down (the pinned
local encoder is hermetic). The reranker service is not composed by the
runtime and is covered by `make demo-ready`, not this block. Per-request
degradation is visible in the outcome envelope (reason code) and in the
content-free `request_degraded correlation_id=… stage=… failure=…` log
line.

### Recovery (rehearsed against the live stack, 2026-08-23)

Exact commands; no manual database edits anywhere.

```bash
# 1) Diagnose first: which stage is degraded?
healthcare-rag doctor --format json          # look at readiness + degradation
healthcare-rag service smoke --format json   # disposition/reason/timing

# 2) One service down (embedding, reranker, or weaviate):
docker compose ps                            # confirm which container is unhealthy
docker compose start embedding-service       # or: reranker-service / weaviate
make demo-ready                              # full fail-closed readiness gate

# 3) Stale index (object count/schema/fingerprint drift):
make demo-index                              # build + reconcile + health (fail-closed)
# Repair a drifted/tampered index:
make demo-reset && make demo-up && make demo-index

# 4) Explicit degradation (operator choice, never automatic):
RETRIEVAL_PROFILE=lexical-baseline-v1 healthcare-rag doctor --format json
#   -> profile: "lexical-baseline-v1" confirms the switch; semantic stages abstain.

# 5) Budget/retry tuning (reviewed bounds only):
#   edit configs/retrieval/degradation.yaml, then restart the app service:
docker compose restart healthcare-rag-service
```

Chaos-verified behaviors (captured 2026-08-23 against the live stack):
stopping `embedding-service` or `weaviate` makes queries abstain with
`retrieval_unavailable` (bounded retries, then typed failure); restarting
the container and waiting for its healthcheck restores answers without any
manual step; deleting one index object makes a count-pinned `open()` fail
closed with `WeaviateSchemaError` (restored by the idempotent UUID upsert);
a manifest whose corpus fingerprint disagrees fails closed at composition;
a 20-request concurrent storm against a stopped Weaviate completes with 20
abstentions inside the request budget — no circuit breaker is needed. See
`tests/integration/test_resilience_live.py` (run with `WEAVIATE_LIVE_TESTS=1`).
