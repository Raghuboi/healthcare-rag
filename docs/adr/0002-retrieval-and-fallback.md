# 0002: Retrieval and fallback

- Status: Accepted
- Date: 2026-08-24

## Context

The original template already performed semantic retrieval: Weaviate's
`text2vec-openai` vectorizer called the OpenAI embedding API during import
and hybrid queries, so the baseline ran BM25 + dense hybrid with OpenAI
embeddings and no reranking. The product decision requires measured hybrid
retrieval, bounded query rewriting, learned reranking, and a fallback story
that never weakens policy or exact source validation. Earlier designs
either shipped a multi-container model platform (harder to run than the
template) or left the learned reranker inert.

## Decision

1. **Hybrid is the recommended, evaluated mode.** Weaviate BM25 + dense
   search (`alpha=0.5`) per ranked query over bounded deterministic
   rewrites (original query mandatory and highest-weighted, at most three
   variants), fused with weighted reciprocal-rank fusion (`k=60`, variant
   weight 0.25) by canonical evidence ID.
2. **Learned reranking is active in the reference profile.** A bounded
   cross-encoder reranks the fused candidates: local in-process (default),
   external HTTP API (optional), or external with an observable local
   fallback when the external backend fails. `none` is an explicit
   compatibility control, never a silent default.
3. **BM25 lexical is an explicit compatibility mode.** `RETRIEVAL_MODE=
   lexical` requires only Weaviate and no embedding model. It is selected
   at startup, reported in `doctor`/`/healthz`/CLI startup, never attached
   to hybrid metrics, and never chosen silently mid-request.
4. **Embedding is provider-neutral.** `local` (FastEmbed), `openai-
   compatible` API, or an optional HTTP service; the application supplies
   vectors to Weaviate so no provider key passes through Weaviate and model
   identity stays in the pinned index manifest.
5. **Two explicit run modes.** `APP_MODE=reference` requires hybrid +
   learned reranking + provider generation + a matching pinned index and
   never downgrades (startup fails closed otherwise). `APP_MODE=auto`
   resolves the best available backends at startup — hybrid → explicit
   lexical, external reranker → local → none, provider → extractive — with
   every degraded choice visible in diagnostics.
6. **Failures map to typed abstention, never silent fallback.** A Weaviate,
   embedding, or generation outage yields a typed non-answer; an external
   reranker failure falls back to the evaluated local model only when
   configured, with degraded state reported.

## Consequences

- The operating model mirrors the template: Weaviate in Docker
  (`docker-compose.yml`), host Python application, one `.env` file;
  optional model HTTP services only via `docker-compose.models.yml`.
- Reference mode is the source of the semantic-retrieval metrics; the
  lexical compatibility profile is usable but never contributes those
  metrics.
- Policy and exact source validation are identical in every mode and are
  independent of optional dense inference.
- The active reranker must actually be called in the reference profile; a
  missing local model is an actionable startup error, never a silent skip.
