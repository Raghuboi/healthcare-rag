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
the host. The default Compose profile runs only Weaviate; the optional
`models` profile adds embedding and reranking APIs. Published ports bind to
`127.0.0.1`.

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
cp .env.example .env
uv sync --locked
docker compose up -d --wait
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag doctor --format json
```

`APP_MODE=auto` is the zero-configuration default. With an embedding endpoint it
builds the hybrid index; without one it builds a Weaviate BM25 index. Local
FlashRank supplies learned reranking. A generation key is optional: auto uses
the exact-span extractive generator when none is configured.

Ask directly:

```bash
uv run healthcare-rag ask "How should Lipitor be stored?"
uv run healthcare-rag ask --format json "What is Luxturna indicated for?"
uv run healthcare-rag chat --session demo
uv run healthcare-rag history list
uv run healthcare-rag history clear demo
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

Start the optional embedding and reranking APIs for reference mode with
`docker compose --profile models up -d --wait`.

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

## Source onboarding

Docling is optional and kept out of the default install:

```bash
uv sync --locked --group ingest
uv run healthcare-rag ingest \
  --product luxturna \
  --source data/monographs/luxturna.pdf \
  --output data/chunks/luxturna.json
```

The command preserves page, heading, product, source revision, and stable
evidence identity, then updates `data/manifest.json` atomically. It refuses the
existing canonical output unless `--force` is supplied, so replacement remains
an explicit reviewed action. Run `healthcare-rag index` after onboarding.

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
uv run ruff format --check healthcare_rag tests
uv run ruff check healthcare_rag tests
uv run mypy healthcare_rag
uv run pytest -q                        # 164 collected: 157 pass, 7 opt-in integration skips
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline
```

The offline gate is formatting, lint, types, the full test suite, the eval run,
query-planning comparison, and accepted-baseline verification. The live tier
(`WEAVIATE_LIVE_TESTS=1 uv run pytest -q tests/integration/test_weaviate_live.py
tests/integration/test_resilience_live.py` against a rebuilt index) exercises
the real stack. Wheel build/smoke and the release gate are separate release
commands.

The reviewed behavior, retrieval, grounding, and failure datasets are frozen
evidence; `tests/evaluation/baseline.json` locks dataset, evaluator, corpus, and
accepted-result fingerprints. Quality thresholds are never weakened to obtain
a green run. Blind holdouts are never tuned. Fresh measured results
and limitations are documented in `docs/evaluation.md`.

## Repository map

- `healthcare_rag/` — policy, retrieval, reranking, generation, validation,
  transports, and one composition root.
- `data/` — canonical manifest, 518 chunks, and three source monographs.
- `tests/` — compact unit/integration/mutation proof.
- `docs/` — architecture, operations, safety, evaluation, and four ADRs.

HTTP and MCP transports are stateless. The interactive CLI (`chat`) may keep a
bounded, gitignored local history (`.local/history`, at most 10 exchanges /
20 turns of at most 1000 characters each) of safe factual turns only; urgent,
identifying, prompt-extraction, and personal-medication turns are never
written, and `healthcare-rag history list|clear` manages sessions. Prior
assistant messages are never treated as monograph evidence. Diagnostics and
logs contain metadata only, never raw queries, prompts, evidence text, provider
output, or credentials.

## Documentation

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/operations.md`](docs/operations.md)
- [`docs/evaluation.md`](docs/evaluation.md)
- [`docs/safety.md`](docs/safety.md)
- [`AGENTS.md`](AGENTS.md)
