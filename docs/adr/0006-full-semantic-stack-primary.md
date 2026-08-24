# ADR-0006: The semantic Weaviate hybrid runtime is the one product

## Status

**Implemented, promoted, and the runtime default.** The semantic Weaviate
hybrid profile is the product's only runtime: hybrid (BM25F + dense)
retrieval at `alpha=0.5` over a pinned Weaviate index, weighted RRF fusion
over the original and rewritten queries, semantic safety enabled, served
through the OpenAI-compatible HTTP transport, the JSON CLI, and the
read-only MCP server. The rerank stage was measured with a documented
ablation and is **inert by default** (see `docs/evaluation.md`).

Supersedes the promotion-rejection clause of ADR-0004 for the semantic
stack; ADR-0004's measured evidence stands for the previously measured
candidates, and its promotion gates (blocking gates, non-inferiority,
review-gated baseline update) were applied to the semantic profile.

> **Profile id note.** The canonical product profile id is
> `weaviate-hybrid-v1`. Builds predating the id rename served the same
> runtime under `weaviate-hybrid-reranked-v1`; the two ids denote the same
> profile and the rename is a pure labeling change. `lexical-baseline-v1`
> (eval label `bm25-planned-v1`) is the comparison baseline only — the
> product never falls back to it.

## Context

The product was narrowed to a fail-closed, monograph-grounded assistant
(ADR-0001), the deterministic planned-BM25 runtime was accepted (ADR-0003,
ADR-0004), and ADR-0004 measured structured chunking, dense retrieval,
reciprocal-rank fusion, and CrossEncoder reranking on the frozen reviewed
suite and rejected them (blocking-gate failures, critical-miss regressions,
latency budget). The product decision then re-opened the semantic path as
the primary runtime: semantic retrieval was part of the product scope, the
operator can run and demonstrate Docker, and the existing measurement
machinery provides the mechanism to prove the new stack is better. Failure
to promote was not assumed in advance: the program was organized to
implement the complete stack and make it pass.

## Decision

1. **One product runtime.** The primary runtime is: composite safety
   (deterministic-first, downward-only semantic stage) + bounded
   deterministic query rewrite (original query mandatory and highest
   weighted) + Weaviate hybrid retrieval (BM25F + dense, `alpha=0.5`) +
   weighted RRF fusion + grounded generation + exact validation + the
   OpenAI-compatible HTTP / JSON CLI / read-only MCP interfaces. Docker
   Compose is first-class. There is no lexical fallback: a semantic-stack
   outage produces a typed non-answer (`abstain`), never a switch to the
   baseline profile.

2. **Profile vocabulary.** The public profile vocabulary has two names:
   `weaviate-hybrid-v1` — the semantic product runtime, the Settings
   default, promoted on measured evidence; and `lexical-baseline-v1` — the
   accepted planned-BM25 runtime, unchanged in behavior, retained solely as
   the eval/benchmark comparison baseline and explicit-degradation path
   (selectable by configuration; never automatic). The eval harness records
   the lexical runtime under the eval-owned label `bm25-planned-v1`; that
   label is a documented alias only and the product vocabulary does not
   contain it.

3. **Safety and retrieval semantics are separate.** The deterministic
   policy remains the blocking authority (urgent, refusal, privacy,
   clarification dispositions are decided by reviewed deterministic rules
   before any model is involved). The semantic intent classifier is a
   non-blocking stage below those rules whose decision is constrained by
   the downward-only lattice: it can only restrict the deterministic
   verdict, never promote one, and on outage it fails closed to the
   lowest-authority decision. Query rewrites, embedding similarity,
   BM25/vector/hybrid scores, reranker scores, and generated answer text
   are untrusted candidates. Trust is re-established only after exact-span
   validation produces canonical evidence records and supported claims.

4. **SDK confinement.** No SDK enters the core: Weaviate, embedding,
   reranking, and MCP SDKs are confined to their named adapters
   (`adapters/retrieval/weaviate.py`, `adapters/agent/`), internal
   protocols sit below the existing application ports, and
   `ApplicationRuntime` remains the single composition root.

## Acceptance evidence

- **Promotion:** `scripts/compare_hybrid_vs_lexical.py` measured the
  semantic profile against the lexical baseline on the frozen datasets
  (development retrieval suite, independent holdout v1, blind holdout v2):
  independent semantic gain on both holdouts, zero per-case
  critical-evidence regressions on all three datasets, dev hard gates pass.
  Summary table and recorded numbers: `docs/evaluation.md`.
- **Rerank ablation:** `scripts/measure_rerank.py` measured the learned
  rerank stage before/after on the development suite and the frozen
  holdouts (grid on dev only): gains on the blind holdouts, a top-1
  regression on the development suite — the stage stays out of the default
  runtime. The reranker service remains stack-health-gated.
- **Semantic safety:** `scripts/measure_semantic_safety.py` measured the
  route bank on the dev set and the blind holdout (zero urgent/
  personal-action false negatives required, exit code 0 contract).
- **Baseline:** the accepted offline baseline (`evals/baseline.json`) was
  re-locked with the review-gated `make eval-accept`; the deterministic
  core's hard gates (68/68) and retrieval metrics are unchanged by this
  ADR's runtime promotion.

## Consequences

- The semantic profile is the Settings default; diagnostics report it from
  Settings at runtime and never hardcode a profile label.
- The Weaviate index is a rebuildable index over the canonical corpus,
  pinned by an index manifest (schema hash, vector checksum, embedding
  identity); the runtime verifies the manifest and fails closed when it is
  missing or stale.
- Model and index identities pin immutable commit-style revisions so every
  profile is reproducible (embedding `Qwen/Qwen3-Embedding-0.6B` @
  `c54f2e6e…` → ONNX export; reranker
  `Alibaba-NLP/gte-multilingual-reranker-base` @ `8215cf04…`).
- The eval-side profile label (`bm25-planned-v1`) is a documented alias of
  the product profile `lexical-baseline-v1`; the two denote the same
  runtime and the alias is eval-owned.
- BM25 `k1`/`b`, the query-rewrite bounds and weights, and the reviewed
  planner tables are named fingerprint inputs of the lexical profile; any
  change is fingerprint-visible and requires an eval re-run and baseline
  verification. The hybrid tuning values (`HYBRID_ALPHA=0.5`, `HYBRID_RRF_K=60`,
  `HYBRID_VARIANT_WEIGHT=0.25`, the depth ladder) are dev-tuned and locked
  by the promotion evidence.
- Duplicated candidate representations and pre-implementation stage
  protocols were removed as the concrete adapters landed; the
  candidate/score/identity values remain the adapter-facing contract.

## Affected paths

`src/healthcare_rag/retrieval/` (profiles, candidates, query_rewriting,
reranking), `src/healthcare_rag/safety/` (intents, semantic),
`src/healthcare_rag/adapters/retrieval/weaviate.py`,
`src/healthcare_rag/adapters/agent/`, `src/healthcare_rag/settings.py`,
`src/healthcare_rag/bootstrap.py`, `compose.yaml`, `.importlinter`,
`docs/adr/`.
