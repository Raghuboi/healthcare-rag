# Healthcare RAG

A policy-first assistant for factual questions grounded in the shipped Canadian
Lipitor, metformin, and Luxturna product monographs.

> The application decides whether it may answer before it searches.

Every request has one typed outcome: `answer`, `clarify`, `abstain`, `refuse`,
or `urgent_redirect`. Personal clinical decisions and emergencies stop before
retrieval or generation. Answers are rendered only from exact spans in the
shipped monographs; generated prose is never trusted as evidence.

## Quickstart

Prerequisites: Git, `uv`, and Docker Compose. The Python application runs on
the host; only Weaviate runs in Docker. Published ports bind to `127.0.0.1`.

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
cp .env.example .env
uv sync --locked
uv run healthcare-rag models prepare
docker compose up -d --wait
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag doctor --format json
```

`APP_MODE=auto` is the reviewer-friendly default. With an embedding endpoint it
builds the hybrid index; without one it builds a Weaviate BM25 index. Local
FlashRank supplies learned reranking. A generation key is optional: auto uses
the exact-span extractive generator when none is configured.

Ask directly:

```bash
uv run healthcare-rag ask "How should Lipitor be stored?"
uv run healthcare-rag ask --format json "What is Luxturna indicated for?"
```

Or expose the same authority through the loopback OpenAI-compatible transport:

```bash
uv run healthcare-rag serve --host 127.0.0.1 --port 8102
curl -s http://127.0.0.1:8102/v1/chat/completions   -H 'Content-Type: application/json'   -d '{"model":"healthcare-rag-v1","messages":[{"role":"user","content":"How should Lipitor be stored?"}]}'
```

`healthcare-rag-v1` is the app's public model id: `/v1/models` lists it and
`/v1/chat/completions` accepts it (any other id is rejected with
`model_not_found`). The optional `GENERATION_MODEL` is a separate, provider-side
id sent to the configured OpenAI-compatible endpoint — never a wire identity.

The read-only MCP interface is available as `uv run healthcare-rag-mcp`.

## Two startup modes

Backends are probed once at startup. A request never changes mode or silently
switches a failed reranker.

| Mode | Retrieval | Reranking | Generation | Startup contract |
| --- | --- | --- | --- | --- |
| `auto` (default) | hybrid when the pinned embedder and matching hybrid manifest are healthy; otherwise Weaviate BM25 | healthy external endpoint, otherwise local FlashRank, otherwise none | configured OpenAI-compatible provider, otherwise extractive | always starts; fallbacks and reasons are visible in `doctor` and `/healthz` |
| `reference` | pinned hybrid only | learned reranker required | provider required | rejects startup if any required capability or index identity is missing |

```env
APP_MODE=auto
# GENERATION_API_KEY=...
# GENERATION_BASE_URL=https://api.openai.com/v1
# RERANKER_BASE_URL=http://127.0.0.1:8002
# EMBEDDING_BASE_URL=http://127.0.0.1:8001
```

See `.env.example` for the complete, flat configuration. There are no named
retrieval profiles or compatibility aliases.

## Request flow

```mermaid
flowchart LR
    U[CLI / HTTP / MCP] --> P{Deterministic policy}
    P -->|urgent, personal, unsupported, ambiguous| N[Typed non-answer]
    P -->|may answer| Q[Bounded query variants]
    Q --> W[(Weaviate)]
    W --> F[BM25 + optional dense fusion]
    F --> R[Learned reranker]
    R --> G[Bounded generation]
    G --> V{Exact source support}
    V -->|valid| A[Answer + source pointers]
    V -->|invalid| X[Abstain]
```

The shipped pipeline preserves the useful inherited core: real Canadian
monographs, Docling-derived canonical chunks, Weaviate, BM25 plus dense hybrid
retrieval, and generated answers. It adds deterministic authority, bounded
rank fusion and reranking, exact citation validation, typed failures, and an
executable evaluation boundary.

Luxturna support is intentionally narrow: factual monograph information and
factual indication only. The application does not interpret genetic results,
determine retinal viability, or decide treatment eligibility.

## Index and diagnostics

```bash
uv run healthcare-rag index --mode auto             # idempotent
uv run healthcare-rag index --mode hybrid --reset   # strict vector path
uv run healthcare-rag index --mode lexical --reset  # no embedding endpoint
uv run healthcare-rag doctor
uv run healthcare-rag models
```

The index is rebuildable. `data/manifest.json`, `data/chunks/*.json`, and the
three source PDFs under `data/monographs/` are the canonical source of truth.
The index command writes its manifest only after schema, count, identity, and
mode-specific verification pass.

## Failure behavior

| Failure | Result |
| --- | --- |
| Weaviate unavailable | factual requests become typed retrieval abstentions; urgent/refused paths still short-circuit |
| Embedder unavailable | auto resolves BM25 at startup; reference rejects startup |
| Reranker request fails | typed retrieval abstention, never a silent skip |
| Provider unavailable | typed generation abstention |
| No provider configured in auto | exact-span extractive generation |
| Index or model identity drifts | hybrid/reference path fails closed |
| Generated citation is not an exact source span | abstain |
| External cancellation | propagates to the process boundary |

SDK timeouts are strictly below their stage budgets, and stage budgets are
strictly below the total request deadline.

## Evaluation and quality gates

```bash
make check-fast       # formatting, imports, lint, types, focused tests
make check            # full 246-test suite, evals, baseline, mutation, privacy
make check-live       # real Weaviate index, live tests, HTTP rehearsal
make package-smoke    # wheel build + isolated installed CLI
make release-check    # complete release gate on a clean tree
make audit            # explicit network-dependent dependency audit
```

The reviewed behavior, retrieval, grounding, and failure datasets live under
`evals/`. Blind holdouts are frozen and never tuned. `evals/baseline.json`
locks dataset, evaluator, corpus, and accepted-result fingerprints; quality
thresholds are never weakened to obtain a green run. Fresh measured results
and limitations are documented in `docs/evaluation.md`.

## Repository map

- `src/healthcare_rag/` — policy, retrieval, reranking, generation, validation,
  transports, and one composition root.
- `data/` — canonical manifest, 518 chunks, and three source monographs.
- `evals/` — reviewed datasets, runner, gates, and accepted baseline.
- `tests/` — compact unit/integration/mutation proof.
- `demo/` — frozen queries and deterministic rehearsal runner.
- `docs/` — architecture, operations, safety, evaluation, and four ADRs.

No conversation state is retained. Diagnostics and logs contain metadata only,
never raw queries, prompts, evidence text, provider output, or credentials.

## Documentation

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/operations.md`](docs/operations.md)
- [`docs/evaluation.md`](docs/evaluation.md)
- [`docs/safety.md`](docs/safety.md)
- [`docs/adr/README.md`](docs/adr/README.md)
- [`demo/README.md`](demo/README.md)
- [`AGENTS.md`](AGENTS.md)
