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
| `domain/outcomes.py` | Final outcomes | `Answered`, `ClarificationRequired`, `Abstained`, `Refused`, `UrgentRedirect`, `AssistantOutcome`, `OUTCOME_ADAPTER` |
| `domain/supported.py` | Trusted content types | `SupportedClaim`, `SupportedAnswer` |
| `safety/decisions.py` | Typed policy verdict | `PolicyDecision` |
| `safety/normalization.py` | Single normalization | `normalize_query` |
| `safety/rules.py` | Typed rule table | `RULES`, `RuleSpec`, `RuleCategory` |
| `safety/routing.py` | Product routing | `RoutingStatus`, `ProductRoute`, `route_products`, `PRODUCT_ALIASES` |
| `safety/messages.py` | Fixed reviewed copy | `MESSAGES`, `PolicyMessages`, `URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE` |
| `safety/policy.py` | Policy orchestrator | `SafetyPolicy` |
| `generation/contracts.py` | Untrusted output contracts | `GeneratedClaim`, `GeneratedAnswer`, `OUTPUT_SCHEMA_VERSION` |
| `generation/prompts.py` | Prompt manifest + rendering | `load_prompt_manifest`, `get_prompt`, `render_prompt`, `format_evidence_blocks`, `SYSTEM_PROMPT_ID`, `USER_PROMPT_ID` |
| `validation/citations.py` | Trust transition | `support_answer`, `contains_prompt_instruction` |
| `validation/normalization.py` | Span normalization | `normalize_span` |
| `validation/rendering.py` | Trusted rendering | `render_supported` |
| `application/service.py` | One use case | `RagApplicationService` |
| `application/ports.py` | External ports | `PolicyEvaluator`, `Retriever`, `Reranker`, `AnswerGenerator`, `ConversationStore`, `NoOpConversationStore` |
| `application/errors.py` | Typed failures | `HealthcareRagError`, `CorpusUnavailable`, `RetrievalUnavailable`, `GenerationUnavailable` (+ `GenerationTimedOut`, `GenerationRateLimited`, `ProviderAuthenticationError`), `ModelOutputInvalid`, `StoreUnavailable` |
| `adapters/retrieval/local_bm25.py` | Default retriever | `LocalBM25Retriever`, `load_local_corpus` |
| `adapters/retrieval/local_dense.py` | Dense/hybrid candidates | `LocalDenseRetriever`, `LocalHybridRetriever`, `build_dense_index`, `load_dense_index` |
| `adapters/generation/extractive.py` | Default generator | `ExtractiveAnswerGenerator` |
| `adapters/generation/openai.py` | Optional generator | `OpenAIAnswerGenerator`, `OwnedOpenAIGenerator`, `create_owned_generator` |
| `adapters/reranking/cross_encoder.py` | Rerank candidates | `CrossEncoderReranker`, `RerankingRetriever`, `NoReranker` |
| `adapters/ingestion/docling.py` | Experimental chunking | Docling converter/chunker adapters |
| `retrieval/index.py` | Immutable lexical index | `LocalCorpusIndex` |
| `retrieval/lexical.py` | BM25 scoring | `bm25_score`, `rank` |
| `retrieval/dense.py` | Dense config/index | `RetrievalConfig`, `DenseIndex`, `rank_dense`, `load_retrieval_config` |
| `retrieval/fusion.py` | RRF candidate | `reciprocal_rank_fusion` |
| `retrieval/reranking.py` | Rerank config | `RerankerConfig`, `apply_rerank_scores`, `load_reranker_config` |
| `retrieval/models.py` | Tokenized docs | `TokenizedDocument`, `ProductStats` |
| `ingestion/models.py` | Corpus contracts | `ChunkRecord`, `IndexFingerprint`, `CorpusSource`, `CorpusManifest`, `MigrationMap` |
| `ingestion/identity.py` | Stable algorithms | `make_chunk_id`, `content_sha256`, `source_sha256`, `make_index_fingerprint`, `tokenize`, `count_tokens` |
| `ingestion/manifest.py` | Corpus validation | `load_manifest`, `validate_corpus`, `write_corpus_manifest` |
| `ingestion/migration.py` | Legacy migration | `convert_legacy_rows`, `migrate`, `MigrationResult` |
| `ingestion/chunking.py` | Chunk configs | `ChunkingConfig`, `load_config`, `candidate_index_fingerprint` |
| `ingestion/cli.py` | Migration CLI | `migrate`, `main` |
| `cli/interactive.py` | Process boundary | `main`, `_render`, `_run_query` |
| `cli/index_admin.py` | Index admin CLI | `main` (`doctor`, `build-index` subcommands) |
| `settings.py` | Validated config | `Settings`, `_corpus_path`, `default_eval_dataset` |
| `bootstrap.py` | Composition/lifecycle | `ApplicationRuntime` |

## Dependency direction

`domain` -> `safety`/`generation`/`validation`/`retrieval`/`ingestion` ->
`application` -> `adapters`/`cli`, wired only in `bootstrap.py`. Concretely:

- `domain/` imports nothing from this package.
- `safety/` imports only domain types and sibling `safety` modules.
- `generation/` imports domain only; its contracts are consumed by
  `validation.citations` for the trust transition.
- `validation/` imports domain (including the trusted supported-content
  types) + generation contracts (to reject untrusted content); it never
  imports adapters or application.
- `retrieval/` and `ingestion/` implement pure, deterministic algorithms and
  never import adapters, application, or the CLI.
- `application/` imports domain and defines ports; it never imports adapters,
  provider SDKs, filesystem, environment, or the CLI.
- `adapters/` implements the application ports and may import domain +
  application + retrieval/ingestion/generation contracts only.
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
- Dense/RRF/rerank and Docling chunking are optional experiments only; they
  never change the default runtime path.

## Focused verification

```bash
uv run pytest tests/unit tests/contract tests/integration -q
uv run mypy src/healthcare_rag
make check
```
