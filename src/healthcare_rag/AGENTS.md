# healthcare_rag package guide

Read root `AGENTS.md` and `CONTEXT.md` first.

## Package map

| Path | Owns | Key symbols |
| --- | --- | --- |
| `domain/strict.py` | Strict model base | `StrictModel` |
| `domain/products.py` | Product vocabulary | `Product` |
| `domain/requests.py` | Request contract | `UserRequest` |
| `domain/reasons.py` | Outcome vocabulary | `Disposition`, `ReasonCode` |
| `domain/evidence.py` | Evidence contracts | `Evidence`, `Citation` |
| `domain/claims.py` | Claim trust types | `GeneratedClaim`, `GeneratedAnswer`, `SupportedClaim`, `SupportedAnswer` |
| `domain/outcomes.py` | Final outcomes | `Answered`, `ClarificationRequired`, `Abstained`, `Refused`, `UrgentRedirect`, `AssistantOutcome`, `OUTCOME_ADAPTER` |
| `safety/decisions.py` | Typed policy verdict | `PolicyDecision` |
| `safety/normalization.py` | Single normalization | `normalize_query` |
| `safety/rules.py` | Typed rule table | `RULES`, `RuleSpec`, `RuleCategory` |
| `safety/routing.py` | Product routing | `RoutingStatus`, `ProductRoute`, `route_products`, `PRODUCT_ALIASES` |
| `safety/messages.py` | Fixed reviewed copy | `MESSAGES`, `PolicyMessages`, `URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE` |
| `safety/policy.py` | Policy orchestrator | `SafetyPolicy`; re-exports `PolicyDecision`, `URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE` |
| `application/service.py` | One use case | `RagApplicationService` |
| `application/ports.py` | External ports | `Retriever`, `AnswerGenerator`, `ConversationStore`, `NoOpConversationStore` |
| `application/validation.py` | Evidence validation | `normalize_span`, `support_answer`, `render_supported` |
| `application/errors.py` | Typed failures | `HealthcareRagError`, `CorpusUnavailable`, `RetrievalUnavailable`, `GenerationUnavailable` (+ `GenerationTimedOut`, `GenerationRateLimited`, `ProviderAuthenticationError`), `ModelOutputInvalid`, `StoreUnavailable` |
| `adapters/local_retriever.py` | Local retrieval | `JsonMonographRetriever` |
| `adapters/generators.py` | Generators | `ExtractiveAnswerGenerator`, `OpenAIAnswerGenerator` |
| `ingestion/schema.py` | Corpus records | `ChunkRecord`, `IndexFingerprint`, `make_chunk_id`, `convert_legacy_chunks` |
| `ingestion/cli.py` | Migration CLI | `migrate`, `main` |
| `cli/interactive.py` | Process boundary | `main`, `_render`, `_run_query` |
| `settings.py` | Validated config | `Settings`, `_corpus_path`, `default_eval_dataset` |
| `bootstrap.py` | Composition/lifecycle | `ApplicationRuntime` |

## Dependency direction

`domain` -> `safety`/`application` -> `adapters`/`cli`, wired only in
`bootstrap.py`. Concretely:

- `domain/` imports nothing from this package.
- `safety/` imports only domain types and sibling `safety` modules.
- `application/` imports domain and defines ports; it never imports adapters,
  provider SDKs, filesystem, environment, or the CLI.
- `adapters/` implements the application ports and may import domain +
  application only.
- `cli/` and `bootstrap.py` are the only places that construct concrete
  adapters and own their lifecycle; `bootstrap.ApplicationRuntime` closes only
  clients it created (borrowed clients stay caller-owned) and is idempotent.

Runtime code never imports `tests` or `evals`. `bootstrap.py`/`settings.py` are
never imported by adapters or services.

## Cross-cutting rules

- Pydantic `StrictModel` boundaries reject extra fields and freeze mutation;
  do not loosen them.
- Keep the `Disposition` and `ReasonCode` vocabulary stable; adding or renaming
  a value requires updating domain, safety, application, tests, eval cases,
  `CONTEXT.md`, and the relevant ADR together.
- Typed operational failures (the `application/errors.py` taxonomy) are
  caught only in the service boundary and map to abstention via their stable
  `reason_code`; history catches only `StoreUnavailable` and logs sanitized
  metadata. Unexpected programming defects and `asyncio.CancelledError`
  propagate to the process boundary.
- No raw health content in `repr`, logs, or serialized operational output.

## Focused verification

```bash
uv run pytest tests -q
uv run mypy src/healthcare_rag/domain src/healthcare_rag/safety src/healthcare_rag/application \
  src/healthcare_rag/adapters src/healthcare_rag/ingestion src/healthcare_rag/settings.py \
  src/healthcare_rag/bootstrap.py src/healthcare_rag/cli/interactive.py
make check
```
