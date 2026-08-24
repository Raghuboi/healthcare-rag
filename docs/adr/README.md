# Architecture decision records

Accepted decisions for the repository, in chronological order. Read this
index first, then the record that covers the path you are about to change.

| # | Title | Status | Decision (one line) | Affected paths |
| --- | --- | --- | --- | --- |
| 0001 | Narrow the product to monograph-grounded information | Accepted | The product answers factual, non-personalized questions grounded in the shipped Lipitor/metformin monographs through five explicit dispositions; deterministic policy precedence (urgent, identifying data, prompt extraction, personalized, routing, answer) runs before retrieval or generation. | `src/healthcare_rag/safety/`, `src/healthcare_rag/domain/`, `docs/safety-boundaries.md` |
| 0002 | Use one fail-closed sequential application flow | Accepted | `RagApplicationService` is the only production response lifecycle (policy -> routing -> retrieval -> generation -> exact-span validation -> render); dependency failures can only lower authority to `abstain`; the CLI renders only the final outcome. | `src/healthcare_rag/application/`, `src/healthcare_rag/bootstrap.py`, `src/healthcare_rag/cli/` |
| 0003 | Prefer a local deterministic baseline and optional model generation | Accepted | Default runtime is deterministic product routing, local BM25 over shipped canonical chunks, and extractive exact-span answers - fully offline; OpenAI generation is optional behind the same typed port; no vector store, DI, or RAG framework is required. | `pyproject.toml`, `src/healthcare_rag/adapters/`, `src/healthcare_rag/retrieval/` |
| 0004 | Measured retrieval scope - accept BM25 with bounded query planning; reject chunking, dense, RRF, and CrossEncoder promotion | Accepted (consolidates and supersedes former 0004-0007) | Promoted profile `bm25-planned-v1`; structured chunking, dense retrieval, reciprocal-rank fusion, and CrossEncoder reranking were measured on the frozen reviewed suite and rejected (blocking-gate failures, critical-miss regressions, latency budget); evidence is preserved in `docs/evaluation.md`. | `src/healthcare_rag/retrieval/`, `evals/`, `docs/evaluation.md` |
| 0005 | Retain repository-owned deterministic eval orchestration | Accepted | Pydantic Evals was measured and rejected as the evaluation runtime (duplicated core, 11 extra locked packages, ~29x slower); the repository-owned deterministic eval core remains the single evaluation path. | `evals/` |
| 0006 | The semantic Weaviate hybrid runtime is the one product | **Implemented, promoted, and the runtime default** (supersedes the promotion-rejection clause of 0004 for the semantic stack; 0004's measured evidence stands for the previously measured candidates) | The product runtime is composite safety (deterministic-first, downward-only semantic stage) + bounded query rewrite (original highest weighted) + Weaviate hybrid retrieval (BM25F + dense, alpha 0.5) + weighted RRF + grounded generation + exact validation + OpenAI-compatible HTTP / JSON CLI / read-only MCP; `weaviate-hybrid-v1` is the Settings default; `lexical-baseline-v1` (eval label `bm25-planned-v1`) is the comparison baseline only — no lexical fallback; the rerank stage was measured with a documented ablation and is inert by default. | `src/healthcare_rag/retrieval/`, `src/healthcare_rag/safety/`, `src/healthcare_rag/adapters/`, `src/healthcare_rag/settings.py`, `src/healthcare_rag/bootstrap.py`, `compose.yaml`, `.importlinter`, `docs/adr/` |

## Conventions

- Status is `Accepted` for every record above; superseded records are
  consolidated (see 0004) and their history lives in git.
- Changing a decision recorded in an ADR requires a new ADR and an update to
  this index; the recorded decision text itself is not edited retroactively.

## Superseded notes

- ADR-0002's decision text mentions "the default conversation store is a
  no-op." The conversation port was subsequently removed entirely: the final
  system retains no conversation state (see the README's state notes and
  `docs/evaluation.md`). The decision's core — one fail-closed sequential
  application flow — remains in force.
- ADR-0004's promotion-rejection clause (rejecting dense retrieval,
  reciprocal-rank fusion, and CrossEncoder reranking) is superseded by
  ADR-0006 for the semantic stack; ADR-0004's measured evidence for the
  previously measured candidates stands, and its promotion gates (blocking
  gates, non-inferiority on dev + holdout, review-gated baseline update)
  were applied to `weaviate-hybrid-v1`, which is now implemented, promoted,
  and the runtime default.
