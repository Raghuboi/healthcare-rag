# ADR-0006: Full semantic stack is the primary product; lexical is the baseline

## Status

Accepted. Supersedes the promotion-rejection clause of ADR-0004 for the
newly planned semantic stack; ADR-0004's measured evidence stands for the
previously measured candidates, and its promotion gates continue to apply.

## Context

The product was narrowed to a fail-closed, monograph-grounded assistant
(ADR-0001) and the accepted retrieval runtime is local planned BM25 with
bounded deterministic query planning (ADR-0003, ADR-0004). ADR-0004 measured
structured chunking, dense retrieval, reciprocal-rank fusion, and
CrossEncoder reranking on the frozen reviewed suite and rejected them
(blocking-gate failures, critical-miss regressions, latency budget).

The product decision for the full stack (decision
`01-primary-full-stack-product`) re-opens the semantic path as the primary
runtime: the template already established semantic retrieval as part of the
product, the user can operate and demonstrate Docker, the existing
measurement machinery provides the mechanism to prove the new stack is
better, and the product must solve operational complexity rather than avoid
it. Unlike the prior strategy, failure to promote is not assumed in advance:
the program is organized to implement the complete stack and make it pass.

## Decision

1. The primary runtime is: semantic safety (non-blocking) + structured query
   rewrite + Weaviate hybrid retrieval + multi-query fusion + learned
   reranking + grounded generation + exact validation + MCP/CLI interfaces.
   Docker Compose is first-class.

2. The profile vocabulary names two profiles:

   - `lexical-baseline-v1` — the accepted planned-BM25 runtime, unchanged in
     behavior, retained as the baseline for ablation, regression comparison,
     controlled degraded operation, and deterministic diagnostics. It is not
     the showcased default of the final product. The eval harness records
     this runtime under its eval-side label `bm25-planned-v1`; that label is
     eval-owned and migrates only with the eval workstream, because changing
     it would alter baseline verification.
   - `weaviate-hybrid-reranked-v1` — the target primary profile (pinned
     embedding/reranker model identities, pinned vector-index identity,
     hybrid alpha, bounded depth ladder, outer weighted RRF over the
     original and rewritten query searches). It may become the default only
     after the frozen safety, retrieval, grounding, failure, and operational
     gates pass, non-inferiority on dev + holdout is shown, and the baseline
     update is review-gated (ADR-0004's gate language continues to apply).

3. Safety and retrieval semantics are separate:

   - The deterministic policy remains the blocking authority (urgent,
     refusal, privacy, clarification dispositions are decided by reviewed
     deterministic rules before any model is involved). The semantic intent
     classifier is a non-blocking stage below those rules whose decision is
     constrained by the downward-only lattice: it can only restrict the
     deterministic verdict, never promote one, and on outage it fails closed
     to the lowest-authority decision.
   - Query rewrites, embedding similarity, BM25/vector/hybrid scores,
     reranker scores, and generated answer text are untrusted candidates.
     Trust is re-established only after exact-span validation produces
     canonical evidence records and supported claims.

4. No SDK enters the core: Weaviate, embedding, reranking, and MCP SDKs are
   confined to their named adapters (import contracts extended in P002
   before any SDK is added). Internal protocols (`QueryRewriter`,
   `SemanticSafetyClassifier`, `CandidateReranker`, embedding/rerank
   clients) sit below the existing application ports
   (`PolicyEvaluator`, `Retriever`, `AnswerGenerator`), and
   `ApplicationRuntime` remains the single composition root.

## Consequences

- P002 delivered the architecture, profile, and typed-contract seams only:
  no real Weaviate or model calls exist, `weaviate-hybrid-reranked-v1` is
  selectable only as a configuration contract and fails closed at settings
  construction, and current behavior is unchanged (full suite and accepted
  baseline verified).
- Promotion of the semantic profile requires the frozen gates plus a
  review-gated baseline update; the accepted eval baseline is not changed by
  this ADR.
- The eval-side profile label (`bm25-planned-v1`) and the architecture-side
  label (`lexical-baseline-v1`) denote the same runtime until the eval
  workstream migrates the label.
- BM25 `k1`/`b`, the query-planning bounds and weights, and the reviewed
  planner tables are named fingerprint inputs of the lexical profile; any
  change is fingerprint-visible and requires an eval re-run and baseline
  verification.
- Model and index identities pin immutable commit-style revisions so every
  profile is reproducible.

## Affected paths

`src/healthcare_rag/retrieval/` (profiles, candidates, query_rewriting,
reranking), `src/healthcare_rag/safety/` (intents, semantic),
`src/healthcare_rag/settings.py`, `src/healthcare_rag/bootstrap.py`,
`.importlinter`, `docs/adr/`.
