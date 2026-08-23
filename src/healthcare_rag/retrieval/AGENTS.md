# Retrieval package guide

Read root AGENTS first.

## Owns

Pure, deterministic retrieval algorithms and configuration contracts; no
provider SDKs, request-time filesystem access, or knowledge of application
ports:

- `index.py`: `LocalCorpusIndex` - immutable precomputed lexical index built once from canonical records, queried by chunk ID; stats precomputed per product.
- `lexical.py`: `bm25_score`, `rank` - pure BM25 scoring/ranking for the default runtime path.
- `query_planning.py`: `QueryPlan`, `PlannedVariant`, `SectionIntent`, `build_query_plan`, `QueryPlanner`, `PLANNER_VERSION`, `planner_sha256` - bounded deterministic query planning.
- `fusion.py`: `reciprocal_rank_fusion` - the single RRF primitive.
- `candidates.py`: `CandidateHit`, `FusedCandidate`, `RerankedCandidate`, model/index identity types - frozen candidate and identity contracts with finite/bounded score validation.
- `profiles.py`: `LexicalBaselineProfileV1`, `WeaviateHybridRerankedProfileV1`, `RetrievalProfile`, `EmbeddingClient` - named, fingerprinted retrieval profile vocabulary (ADR-0006); the weaviate profile is a configuration contract only (no adapter exists).
- `query_rewriting.py`: `QueryRewrite`, `QueryRewriter`, `StructuredQueryRewrite`, `RewriteReason`, `SemanticQueryRewriter`, `rewrite_rejection_reason`, `RewriterConfig` - bounded structured query rewrite values, the full typed rewrite schema (original mandatory, bounded channels, duplicate removal, product/personal/dosage/instruction/source-frame rejection), the internal rewriter protocols, and the validated, fingerprinted configuration contract of the optional semantic rewriter (provider-gated; limits pinned to the reviewed schema caps).
- `reranking.py`: `RerankScore`, `apply_rerank_scores`, `CandidateReranker`, `RerankClient` - identity-preserving reranking contracts and protocols.

## Rules

- Deterministic and pure: no randomness, network, model downloads, or provider SDK imports.
- Query planning is bounded: the untouched original query is always ranked first (V0); at most three lexical variants (<= 48 tokens) come from reviewed, product-free tables, fused with weighted RRF (original 1.0, variant 0.25, k=60). Empty, duplicate, overlong, instruction-like, and product-changing variants are rejected; candidates dedupe by evidence ID. Safety/product routing runs on the original BEFORE planning - the planner never changes routing.
- The default request path performs zero file reads, hashing, corpus tokenization, or index rebuilds. Tokenization is shared with `ingestion/identity.py`; never fork a second tokenizer.
- Structured semantic rewriting (F008) is a typed, bounded retrieval stage below the application ports: the untouched original is mandatory and highest weighted; rewrites preserve product routing by construction (product change, personal data, dosage/treatment advice, instruction-like output, source-frame drops, duplicates, and overlong/bounded-budget violations are rejected at the trust boundary). The deterministic lexical planner is the mandatory fallback and ablation leg; the optional provider channel is configured-not-runnable while the provider SDK is confined out of the build (Import Linter) and resolves fail-closed to the deterministic rewriter. No raw query is ever persisted by the rewriter path.
- Dense retrieval and reranking were rejected candidates under ADR-0004; ADR-0006 re-opens the semantic stack as the primary product (`weaviate-hybrid-reranked-v1`) with contracts in place, but no adapter exists yet and selection fails closed. Promotion still requires passing every blocking retrieval gate, non-inferiority on dev + holdout, and a review-gated baseline update.
- Configs carry fingerprints that feed the eval baseline; changing config semantics requires eval re-run and baseline verification.
## Focused verification

```bash
uv run pytest tests/unit/retrieval -q
uv run mypy src/healthcare_rag/retrieval
```
