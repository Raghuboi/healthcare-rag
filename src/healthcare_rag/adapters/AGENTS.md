# Adapters package guide

Read root, package, and application guides first.

## Owns

Concrete implementations of the application ports:

- `retrieval/local_bm25.py`: `LocalBM25Retriever` — request-path retrieval over
  the immutable `LocalCorpusIndex` built once at startup by `load_local_corpus`
  (canonical-only; missing/stale/legacy corpus raises typed `CorpusUnavailable`
  with the original cause preserved). The request path performs zero file
  reads, hashing, tokenization of the corpus, or index rebuilds.
- `retrieval/local_dense.py`: `LocalDenseRetriever`, `LocalHybridRetriever`,
  `SentenceTransformerEmbedder`, `build_dense_index`, `load_dense_index` —
  optional dense/hybrid candidates (experiment only; never the default).
- `generation/extractive.py`: `ExtractiveAnswerGenerator` (default; quotes
  bounded local evidence).
- `generation/openai.py`: `OpenAIAnswerGenerator` (optional; only active when
  explicitly configured, and still behind the same policy and validator),
  `OwnedOpenAIGenerator` (adapter-owned wrapper holding the provider client
  privately with a public `.generator` and an async `close`),
  `create_owned_generator(api_key, model)` (factory the composition root uses;
  the wrapper owns the returned client's lifecycle).
- `reranking/cross_encoder.py`: `CrossEncoderReranker`, `RerankingRetriever`,
  `NoReranker` — optional reranking candidate (experiment only).
- `ingestion/docling.py`: Docling converter/chunker adapters for the optional
  structured-chunking experiment (never the default chunker).

## Rules

- Implement the `Protocol`s from `application/ports.py`; never import provider
  SDKs into domain, generation, validation, or application.
- The provider SDK (`openai`) is confined to `generation/openai.py`; the
  OpenAI adapter builds its messages from the versioned prompt resources in
  `healthcare_rag/resources/prompts` (rendered deterministically; evidence is
  serialized as untrusted JSON records between the fixed
  `BEGIN_UNTRUSTED_EVIDENCE` / `END_UNTRUSTED_EVIDENCE` sentinels) and
  refuses to run when the declared output schema version drifts.
- Lifecycle: the composition root never touches the SDK. It either borrows a
  caller-supplied `AnswerGenerator` (never closed) or asks
  `create_owned_generator` for an adapter-owned wrapper and closes exactly
  that wrapper; a borrowed generator is only honored for
  `GENERATOR=openai`.
- Map documented provider faults (timeout, auth/permission, rate limit,
  connection, API-status/5xx, response-validation, finish-reason) and corpus
  faults (missing/stale/malformed/legacy data, schema errors) narrowly to the
  typed `application/errors` taxonomy with `raise ... from`; do not leak raw
  provider exceptions, bodies, or corpus content.
- Model output cannot bypass hard policy or exact-span citation validation.
- The OpenAI generator is opt-in: no key, no call; tests use recording fakes
  or injected failures, never real network calls.
- The corpus index is immutable and shared: it is built once at bootstrap and
  injected; adapters must never rebuild, mutate, or re-read corpus files per
  request.
- Document lifecycle/close semantics; no global SDK clients, no import-time
  provider work.

## Focused verification

```bash
uv run pytest tests/contract/test_retriever_adapter.py \
  tests/contract/test_generator_adapters.py tests/contract/test_adapter_error_mapping.py \
  tests/contract/adapters/retrieval/test_local_dense.py \
  tests/contract/adapters/reranking/test_cross_encoder.py \
  tests/contract/adapters/ingestion/test_docling.py \
  tests/integration/test_local_pipeline.py tests/unit/retrieval/test_retrieval_index.py \
  tests/unit/retrieval/test_retrieval_bm25.py -q
uv run mypy src/healthcare_rag/adapters
make check
```
