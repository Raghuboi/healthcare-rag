# Retrieval package guide

Read root, package, and application guides first.

## Owns

Pure, deterministic retrieval algorithms and configuration contracts. This
package has no provider SDKs, no filesystem access at request time, and no
knowledge of application ports:

- `index.py`: `LocalCorpusIndex` — the immutable precomputed lexical index,
  built once from canonical records (`from_records`) and queried by chunk ID
  (`evidence`); stats are precomputed per product.
- `lexical.py`: `bm25_score`, `rank` — the pure BM25 scoring/ranking used by
  the default runtime path.
- `query_planning.py`: `QueryPlan`, `PlannedVariant`, `SectionIntent`,
  `build_query_plan`, `rrf_fuse` — bounded deterministic query planning
  (original query mandatory + up to three reviewed lexical variants, weighted
  RRF fusion) with the reviewed `MORPH_FAMILIES` / `SECTION_INTENTS` tables.
- `models.py`: `TokenizedDocument`, `ProductStats` — tokenization/statistics
  contracts shared with the index.
- `dense.py`: `RetrievalConfig` (fingerprint-stable), `DenseIndex`,
  `rank_dense`, `load_retrieval_config` — the optional dense candidate
  machinery (experiment only).
- `fusion.py`: `reciprocal_rank_fusion` — the optional BM25+dense RRF
  candidate (experiment only).
- `reranking.py`: `RerankerConfig` (validated depths/outage policy,
  fingerprint-stable), `apply_rerank_scores`, `load_reranker_config` — the
  optional reranking candidate (experiment only).

## Rules

- Deterministic and pure: no randomness, no network, no model downloads, no
  provider SDK imports. Optional candidates read precomputed immutable state
  only.
- Query planning is bounded and deterministic: the untouched original query
  is always ranked first (V0); at most three lexical variants (<= 48 tokens
  each) are built from reviewed, product-free tables and fused with weighted
  RRF (original weight 1.0, variant weight 0.25, k=60). Empty, duplicate,
  overlong, instruction-like, and product-changing variants are rejected;
  candidates are deduped by canonical evidence ID. Safety/product routing
  runs on the original BEFORE planning — the planner never changes routing.
- The default request path (BM25 over `LocalCorpusIndex`) performs zero file
  reads, hashing, tokenization of the corpus, or index rebuilds.
- Tokenization is shared with `ingestion/identity.py`; never fork a second
  tokenizer.
- Dense/RRF/reranking are measured experiments, never the default; promoting
  one requires passing every blocking retrieval gate and an accepted,
  review-gated baseline update.
- Configs carry fingerprints that feed the eval baseline; changing a config
  semantics requires eval re-run and baseline verification.
- Never hardcode a raw health span or identifier in tests or fixtures that is
  not already synthetic.

## Focused verification

```bash
uv run pytest tests/unit/retrieval -q
uv run mypy src/healthcare_rag/retrieval
make check
```
