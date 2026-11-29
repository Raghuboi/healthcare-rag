# Healthcare RAG

A Python assistant for factual questions about Canadian drug monographs. It finds relevant passages, checks each quotation against the source, and returns answers with citations.

The project includes monographs for **Lipitor, metformin, and Luxturna**. It runs locally without an API key, with optional embedding, reranking, and language model services for a full retrieval-augmented generation (RAG) pipeline.

## Features

- **Traceable answers.** Answers use validated source quotations with product, page, and document revision references.
- **Flexible retrieval.** Start with Weaviate keyword search (BM25), or add vector search, weighted rank fusion, and model-based reranking.
- **Explicit outcomes.** Every request returns `answer`, `clarify`, `abstain`, `refuse`, or `urgent_redirect`. Policy checks run before retrieval and generation.
- **Three interfaces.** Use the command line, an OpenAI-compatible chat API, or read-only MCP tools.
- **Reproducible evaluation.** Reviewed datasets, frozen holdouts, and a tracked baseline cover retrieval, citations, policy, and failure handling.

**Stack:** Python 3.12–3.13, FastAPI, Pydantic, Weaviate, and Docker Compose. Optional capabilities include Docling ingestion, FlashRank reranking, and OpenAI-compatible model services.

## How it works

```mermaid
flowchart TD
    I["CLI, HTTP, or MCP"] --> P{"Policy and product checks"}
    P -->|Cannot answer| N["Clarify, refuse, redirect, or abstain"]
    P -->|Factual question| R["Retrieve relevant passages"]
    R --> S["Select quotations after optional reranking"]
    S --> V{"Quotations match the source?"}
    V -->|Yes| A["Answer with citations"]
    V -->|No| X["Abstain"]
```

The application validates quotations against the bundled source text before displaying an answer. Retrieval, generation, or citation failures produce an abstention. Backends are selected once at startup, and diagnostics report the selected services and any fallbacks.

## Quick start

Requires Git, [uv](https://docs.astral.sh/uv/), and Docker with Compose. The Python app runs on your machine; Docker runs Weaviate.

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
cp .env.example .env
uv sync --locked
docker compose up -d --wait
uv run healthcare-rag index --mode auto
uv run healthcare-rag doctor
uv run healthcare-rag ask "How should Lipitor be stored?"
```

The default `auto` mode uses keyword search and extracts quotations directly from the documents. No API key or embedding model download is needed. The repository includes **518 preprocessed chunks**, so PDF ingestion is not needed for the first run.

### Command line

```bash
# Get a structured response
uv run healthcare-rag ask --format json "What is Luxturna indicated for?"

# Start an interactive session
uv run healthcare-rag chat --session demo

# Manage saved local sessions
uv run healthcare-rag history list
uv run healthcare-rag history clear demo
```

Named chat sessions keep a bounded local history of permitted factual exchanges. HTTP and MCP do not store conversation history. Logs contain operational metadata, without raw queries, answers, or credentials.

### HTTP API

Start the server:

```bash
uv run healthcare-rag serve --host 127.0.0.1 --port 8102
```

In a second terminal:

```bash
curl -s http://127.0.0.1:8102/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "healthcare-rag-v1",
    "messages": [
      {"role": "user", "content": "How should Lipitor be stored?"}
    ]
  }'
```

Connect compatible clients to `http://127.0.0.1:8102/v1` with model `healthcare-rag-v1`. The server also exposes `/v1/models`, `/healthz`, and `/livez`. Services bind to localhost.

### MCP

Launch `uv run healthcare-rag-mcp` from the project directory. It exposes two read-only tools: `ask_monograph` and `health`.

## Configuration

| Mode | Behavior |
| --- | --- |
| `auto` (default) | Selects available retrieval and reranking services at startup. Uses extractive answers when no generation provider is configured. |
| `reference` | Requires a matching hybrid index, the pinned embedding model, a reranker, and a configured generation provider. Rejects startup when a required capability is missing. |

For the full pipeline:

1. Start the optional model services with `docker compose --profile models up -d --wait`. They download their models on first start.
2. Update `.env` using the reference example in [`.env.example`](.env.example): set `APP_MODE=reference`, the embedding and reranker URLs, and your generation provider credentials and model.
3. Rebuild the index with `uv run healthcare-rag index --mode hybrid --reset`, then run `ask`, `chat`, or `serve` with those saved settings.

`healthcare-rag-v1` identifies this app's API. `GENERATION_MODEL` identifies the model used by an optional generation provider. When configured, that provider receives the generation request.

See [Operations](docs/operations.md) for model preparation, PDF ingestion, index management, and troubleshooting.

## Evaluation

The repository separates offline BM25 evaluation from live hybrid retrieval checks. The datasets cover factual questions, source validation, refusal behavior, and service failures. A tracked baseline detects changes to the corpus, evaluator, and accepted results.

Run the offline checks:

```bash
uv run ruff format --check healthcare_rag tests
uv run ruff check healthcare_rag tests
uv run mypy healthcare_rag
uv run pytest -q
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline
```

See [Evaluation](docs/evaluation.md) for recorded results, holdout comparisons, and live test commands. The benchmarks are small and specific to the included monographs; they do not establish clinical reliability.

## Scope

This project supports factual questions about the three bundled documents. It does not provide diagnosis, personalized treatment advice, or treatment eligibility decisions. The policy uses explicit rules and can miss unfamiliar wording. See [Safety and known limits](docs/safety.md) for the supported boundaries.

## Project guide

| Path | Contents |
| --- | --- |
| [`healthcare_rag/`](healthcare_rag/) | Application, policy, retrieval, generation, validation, and interfaces |
| [`data/`](data/) | Source PDFs, processed chunks, and corpus manifest |
| [`tests/`](tests/) | Unit, integration, mutation, and evaluation suites |
| [Architecture](docs/architecture.md) | Request flow, module boundaries, and runtime design |
| [Design decisions](docs/adr/) | Trade-offs behind policy, retrieval, evaluation, and interfaces |
| [Contributor guide](AGENTS.md) | Development workflow and project conventions |

## License

[MIT](LICENSE).
