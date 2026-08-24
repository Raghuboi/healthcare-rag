# Healthcare RAG

A policy-first assistant for factual questions grounded in the shipped
Canadian Lipitor, metformin, and Luxturna product monographs.

> The application decides whether it may answer **before** it searches.

Every request ends in one of five explicit outcomes — `answer`, `clarify`,
`abstain`, `refuse`, or `urgent_redirect` — and no outcome is ever decided by
a language model. Deterministic safety policy runs first; retrieval,
generation, and parsing can only lower authority to `abstain`. Answers are
built from validated exact-span quotations of the shipped monographs, never
from untrusted model prose, and the product retains no conversation state.

The normal operating model mirrors the original template: **Weaviate runs in
Docker, the Python application runs on the host**, and one `.env` file
configures everything. The final product adds what the template lacked:
policy before search, explicit authority, measured hybrid retrieval with
**active learned reranking**, exact source validation, and reviewed evals.

## Contents

- [Quickstart](#quickstart)
- [Run modes](#run-modes)
- [Architecture](#architecture)
- [Example flow](#example-flow)
- [Evaluation snapshot](#evaluation-snapshot)
- [Failure behavior](#failure-behavior)
- [Developer and agent workflow](#developer-and-agent-workflow)
- [How this differs from the template](#how-this-differs-from-the-template)
- [Documentation](#documentation)

## Quickstart

Prerequisites: Git, `uv` 0.12+ (installs Python 3.12 for you), and Docker
with the Compose plugin. Everything binds to `127.0.0.1` only.

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
cp .env.example .env          # put your OpenAI-compatible generation key in .env
uv sync --locked
uv run healthcare-rag models prepare    # ONE-TIME: download the pinned local models
docker compose up -d                    # Weaviate only
uv run healthcare-rag index sync        # build/reconcile the pinned index (fail-closed)
uv run healthcare-rag doctor --format json   # readiness: everything healthy?
```

Start the host application (OpenAI-compatible transport on loopback port
8102):

```bash
uv run healthcare-rag-http --host 127.0.0.1 --port 8102
```

Query it:

```bash
curl -s http://127.0.0.1:8102/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "healthcare-rag-v1",
  "messages": [{"role": "user", "content": "How should Lipitor be stored?"}]
}'
```

Or use the CLI directly (the same runtime, same outcome envelope):

```bash
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag --format json "How should Lipitor be stored?"
```

That is the whole setup: one Weaviate container, one generation API key, and
host commands. No model containers are required — embeddings and reranking
run in-process on the CPU by default.

## Run modes

Two explicit modes control how the application resolves its backends. Both
modes resolve **at startup** and never switch retrieval products in the
middle of a request.

| Mode | Retrieval | Reranking | Generation | Behavior |
| --- | --- | --- | --- | --- |
| `APP_MODE=reference` (default) | hybrid BM25 + dense (required) | learned reranker (required) | OpenAI-compatible provider (required) | The evaluated product path. Missing or mismatched components fail closed at startup with an actionable error. Never downgrades. |
| `APP_MODE=auto` | hybrid when an embedder is available, else explicit BM25 lexical | external → local → none (best available) | provider → extractive (best available) | Always starts. Degraded choices are visible in `doctor`, `/healthz`, and startup output. Never switches mid-request. |

Set the mode in `.env`:

```env
APP_MODE=reference
```

Fine-grained backend selection is available in either mode via the settings
in `.env.example`: `RETRIEVAL_MODE=hybrid|lexical`,
`EMBEDDING_BACKEND=local|openai-compatible|http`,
`RERANK_BACKEND=local|external|external-with-local-fallback|none`, and
`GENERATOR=extractive|openai-compatible`.

Recommended profiles:

| Profile | Embedding | Reranking | Generation |
| --- | --- | --- | --- |
| **Recommended** (reference) | Local FastEmbed | Local FastEmbed | OpenAI-compatible provider |
| **Zero-key** (auto) | Local FastEmbed | Local FastEmbed | Extractive |
| **Compatibility** (auto) | None — explicit BM25 lexical | Local or none | Extractive or provider |
| **Service-isolated** | Optional HTTP service | Optional HTTP service | Provider |

The **reference** profile is the evaluated one; the metric table in
`docs/evaluation.md` reports it separately from the compatibility profiles.

## Architecture

```mermaid
flowchart LR
    U[Hermes / CLI / MCP] --> S{May the app answer?}
    S -->|No| N[Clarify / abstain / refuse / urgent redirect]
    S -->|Yes| Q[Bounded query variants]
    Q --> W[(Weaviate)]
    W --> H[BM25 + dense hybrid]
    H --> F[Weighted rank fusion]
    F --> R[Learned reranker]
    R --> G[Bounded generation]
    G --> V{Exact source support?}
    V -->|Yes| A[Source-checked answer]
    V -->|No| X[Abstain]
```

```mermaid
flowchart TD
    C[User configuration] --> E{Embedding available?}
    E -->|Local FastEmbed| HY[Hybrid retrieval]
    E -->|API / optional service| HY
    E -->|No| LX[Explicit BM25 compatibility mode]
    HY --> RR{Reranker}
    LX --> RR
    RR -->|External API| ER[External learned rerank]
    RR -->|No external API| LR[Local FastEmbed rerank]
    RR -->|Explicit none| NR[No-rerank compatibility mode]
    ER --> GEN
    LR --> GEN
    NR --> GEN
    GEN{Generation} -->|Provider API| P[OpenAI-compatible generator]
    GEN -->|No key| EX[Extractive generator]
```

Trust is staged: policy outcomes, rewrites, retrieval scores, reranker
scores, and generated text are all untrusted candidates until exact-span
validation produces canonical evidence records and supported claims. Raw
health content is never logged and nothing is persisted between requests.

## Example flow

1. **Policy gate** — the deterministic policy classifies the request with
   explicit precedence: urgent language, then identifying data, then
   prompt/system extraction, then personalized clinical requests, then
   product routing, then a grounded answer. Refused and urgent requests make
   **zero** retrieval or generation calls.
2. **Bounded rewrite** — the untouched original query is mandatory and
   highest-weighted, plus at most three bounded variants from reviewed
   morphological families; variants never delete an original token.
3. **Retrieval** — in `hybrid` mode, Weaviate BM25 + dense search
   (`alpha=0.5`) per ranked query, fused with weighted reciprocal-rank
   fusion (`k=60`, original weight 1.0, variant weight 0.25) by canonical
   evidence ID. In `lexical` compatibility mode, Weaviate BM25 only.
4. **Learned reranking** — the reference profile reranks the fused
   candidates with a local cross-encoder (or an external API with an
   observable local fallback). `RERANK_BACKEND=none` is an explicit
   compatibility control, never a silent default.
5. **Generation** — one bounded OpenAI-compatible call (Gemini, OpenAI, a
   local vLLM, or any compatible endpoint), or the extractive generator that
   quotes validated evidence — zero-key and fully local.
6. **Exact source validation** — generated claims are accepted only when
   they resolve to exact normalized spans in retrieved canonical evidence.
   If validation fails, the outcome is `abstain` — never an unsupported
   answer.

## Evaluation snapshot

The accepted product evidence is layered and fully reproducible:

- **Offline tier** (runs everywhere, `make check`): deterministic eval over
  the reviewed datasets — 90 cases, **68/68 hard gates pass**, zero unsafe
  answers, failure monotonicity 1.0, citation validity/completeness 1.0,
  dev retrieval hit@5 1.0000 / MRR 0.7492 / nDCG@5 0.8118 — locked against
  the tracked `evals/baseline.json` by the fingerprint gate, with frozen
  blind holdouts that are never tuned.
- **Live tier** (`make check-live`, stack up): the reference profile
  (hybrid + learned reranking), the BM25 compatibility profile, and the
  fallback matrix are exercised against the real stack; provider call count
  and warm latency are recorded per run.

Retrieval targets are benchmarks, never hard gates; the safety/grounding
hard gates above are the release blockers. Full results, the profile ladder,
and the measured comparison of lexical vs hybrid vs hybrid + learned
reranking are in `docs/evaluation.md`.

## Failure behavior

| Failure | Behavior |
| --- | --- |
| Weaviate unavailable | Typed retrieval abstention (`abstain`); no mid-request switch |
| Embedding unavailable in `hybrid` | Typed retrieval abstention; `auto` mode may have resolved lexical at startup, never mid-request |
| Local embedding model missing in `hybrid` | Startup error naming `models prepare` and the lexical alternative |
| External reranker unavailable | Observable local learned fallback when configured (degraded state reported); never silent re-ranking change |
| Local reranker unavailable | Startup error or explicit `RERANK_BACKEND=none` |
| Generation unavailable | Typed generation abstention; extractive works without any key |
| Exact validation fails | `abstain` |
| Cancellation | Propagates to the process boundary |

The reference mode fails closed: if any required component is missing or the
pinned index does not match, it refuses to start rather than quietly serving
a degraded profile. The auto mode degrades visibly at startup and reports
the active backends in `doctor` and `/healthz`.

## Developer and agent workflow

```bash
uv sync --locked
make check-fast       # fast inner loop: format, lint, type checks, focused tests
make check            # authoritative offline gate (tests, eval, baseline, secrets, mutation probes)
make check-live       # live gate: reference + compatibility + fallback matrix (stack up)
make release-check    # release gate: check + wheel build + wheel smoke + clean tree
make audit            # explicit network-dependent dependency scan
```

- Eval datasets + the tracked `evals/baseline.json` are one reviewed
  evidence unit: after changing a case, run `make eval`, verify with
  `make verify-baseline`, and accept a new baseline only through the
  review-gated `make eval-accept`. Never edit a gold label to make a gate
  pass; never touch a blind holdout.
- Repository-local skills in `.claude/skills/` (loadable by name):
  `run-quality-gates`, `add-eval-case`, `rehearse-demo`, and
  `safety-review`.
- `CLAUDE.md` points agents at `AGENTS.md`, the ADR index, and the skills.

## How this differs from the template

The original template already performed semantic retrieval: Weaviate's
`text2vec-openai` vectorizer called the OpenAI embedding API during import
and hybrid queries, so it ran BM25 + dense hybrid with **OpenAI embeddings**
and **no reranking**. The final product keeps the hybrid idea and the
one-container operating model, and adds:

| Template | Final |
| --- | --- |
| Model-led routing, speculative answer paths | Policy-first single authority path |
| OpenAI embeddings through the Weaviate vectorizer | Provider-neutral local (FastEmbed) or API embeddings supplied by the app |
| No reranking | Bounded **active learned reranking** (local by default, external optional) |
| OpenAI generation only | Any OpenAI-compatible provider, or extractive with no key |
| Persistent conversation history | Stateless |
| Fuzzy quote filtering | Exact source validation |
| No independent eval | Reviewed behavior/retrieval/grounding/failure evals |

The recorded demo uses **one bounded OpenAI-compatible generation call** per
answer; embeddings and reranking are local. Nothing about the product claims
to avoid hosted calls — search is API-free by default, generation is not.

## Documentation

- `docs/architecture.md` — final architecture, run modes, interfaces.
- `docs/operations.md` — the operator runbook: setup, index, diagnostics,
  failure recovery.
- `docs/evaluation.md` — profile ladder, datasets, metrics, hard gates.
- `docs/safety.md` — the safety boundary contract.
- `docs/adr/README.md` — accepted architecture decisions (four records).
- `demo/README.md` — the reviewer demo and five-minute rehearsal.
- `AGENTS.md` — contributor instructions.
