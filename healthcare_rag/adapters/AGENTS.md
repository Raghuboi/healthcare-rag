# Adapters package guide

Read root, package, and application guides first.

## Owns

Concrete implementations of the application ports:

- `local_retriever.py`: `JsonMonographRetriever` — deterministic routing plus
  lexical (BM25-style) retrieval over the bundled corpus; returns
  `Evidence` tuples with canonical IDs.
- `generators.py`: `ExtractiveAnswerGenerator` (default; quotes bounded local
  evidence) and `OpenAIAnswerGenerator` (optional; only active when the
  operator configures it, and still behind the same policy and validator).

## Rules

- Implement the `Protocol`s from `application/ports.py`; never import provider
  SDKs into domain or application.
- Map expected provider failures to `RetrievalFailure`/`GenerationFailure`;
  do not leak raw provider exceptions or bodies.
- Model output cannot bypass hard policy or exact-span citation validation.
- The OpenAI generator is opt-in: no key, no call; tests use recording fakes
  or injected failures, never real network calls.
- Document lifecycle/close semantics; no global SDK clients, no import-time
  provider work.

## Focused verification

```bash
uv run pytest tests/test_generators.py tests/test_local_pipeline.py -q
uv run mypy healthcare_rag/adapters
make check
```
