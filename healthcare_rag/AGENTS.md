# healthcare_rag package guide

Read root `AGENTS.md` and `CONTEXT.md` first.

## Package map

| Path | Owns | Key symbols |
| --- | --- | --- |
| `domain/models.py` | Trust boundary types | `Disposition`, `ReasonCode`, `Product`, `UserRequest`, `PolicyDecision`, `Evidence`, `Citation`, `Claim`, `GeneratedAnswer`, `AssistantResponse` |
| `safety/policy.py` | Deterministic policy | `SafetyPolicy`, `URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE` |
| `application/service.py` | One use case | `RagApplicationService` |
| `application/ports.py` | External ports | `Retriever`, `AnswerGenerator`, `ConversationStore`, `NoOpConversationStore` |
| `application/validation.py` | Evidence validation | `normalize_span`, `validate_answer`, `render_answer` |
| `application/errors.py` | Typed failures | `HealthcareRagError`, `RetrievalFailure`, `GenerationFailure` |
| `adapters/local_retriever.py` | Local retrieval | `JsonMonographRetriever` |
| `adapters/generators.py` | Generators | `ExtractiveAnswerGenerator`, `OpenAIAnswerGenerator` |
| `ingestion/schema.py` | Corpus records | `ChunkRecord`, `IndexFingerprint`, `make_chunk_id`, `convert_legacy_chunks` |
| `ingestion/cli.py` | Migration CLI | `migrate`, `main` |
| `cli/interactive.py` | Process boundary | `main`, `_render`, `_run_query` |
| `composition.py` | Composition | `Settings`, `build_application` |

## Dependency direction

`domain` -> `safety`/`application` -> `adapters`/`cli`, wired only in
`composition.py`. Concretely:

- `domain/` imports nothing from this package.
- `safety/` imports only domain types.
- `application/` imports domain and defines ports; it never imports adapters,
  provider SDKs, filesystem, environment, or the CLI.
- `adapters/` implements the application ports and may import domain +
  application only.
- `cli/` and `composition.py` are the only places that construct concrete
  adapters and own their lifecycle.

Runtime code never imports `tests` or `evals`. `composition.py` is never
imported by adapters or services.

## Cross-cutting rules

- Pydantic `StrictModel` boundaries reject extra fields and freeze mutation;
  do not loosen them.
- Keep the `Disposition` and `ReasonCode` vocabulary stable; adding or renaming
  a value requires updating domain, safety, application, tests, eval cases,
  `CONTEXT.md`, and the relevant ADR together.
- Typed operational failures (`RetrievalFailure`, `GenerationFailure`) are
  caught only in the service boundary and map to abstention. Unexpected
  programming defects propagate to the process boundary.
- No raw health content in `repr`, logs, or serialized operational output.

## Focused verification

```bash
uv run pytest tests -q
uv run mypy healthcare_rag/domain healthcare_rag/safety healthcare_rag/application \
  healthcare_rag/adapters healthcare_rag/ingestion healthcare_rag/composition.py \
  healthcare_rag/cli/interactive.py
make check
```
