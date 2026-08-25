# 0002: Retrieval and fallback

- Status: Accepted
- Date: 2026-08-24

## Context

The inherited product already used Weaviate BM25+dense hybrid retrieval but
depended on provider coupling and had no reranker. A fresh installation needs a path that
runs without hidden model containers and a strict measured path that never
degrades silently.

## Decision

1. Weaviate remains the only product retrieval store. The application supplies
   vectors; Weaviate never owns a provider key.
2. Bounded deterministic query variants and weighted reciprocal-rank fusion
   preserve the untouched original query as the highest-weighted variant.
3. Learned reranking is active. Auto selects a healthy external reranker,
   otherwise local FlashRank, otherwise none. The selected reranker is fixed
   for the process; a request-time outage becomes typed retrieval abstention.
4. Embeddings come from an optional pinned HTTP endpoint. Auto resolves to
   Weaviate BM25 when it is unavailable. Reference requires it and a matching
   hybrid index manifest.
5. `APP_MODE=auto` is the default and always starts with visible degraded
   stages/reasons. `APP_MODE=reference` requires hybrid retrieval, learned
   reranking, and provider generation and rejects startup otherwise.
6. Lexical and hybrid index modes share canonical properties and deterministic
   UUIDs. Hybrid additionally pins and verifies embedding identity and vectors.

## Consequences

- The normal stack is host Python plus one explicitly version-tagged Weaviate container.
- BM25 is a product fallback, not a separately named profile and never a
  mid-request switch.
- Policy and exact source validation are identical in both modes.
- Reference metrics may be claimed only from a fresh reference run; offline
  BM25 metrics are reported separately.
