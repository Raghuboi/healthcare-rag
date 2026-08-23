# Architecture decision records

Accepted decisions for the repository, in chronological order. Read this
index first, then the record that covers the path you are about to change.

| # | Title | Status | Decision (one line) | Affected paths |
| --- | --- | --- | --- | --- |
| 0001 | Narrow the product to monograph-grounded information | Accepted | The product answers factual, non-personalized questions grounded in the bundled Lipitor/metformin monographs through five explicit dispositions; deterministic policy precedence (urgent, identifying data, prompt extraction, personalized, routing, answer) runs before retrieval or generation. | `src/healthcare_rag/safety/`, `src/healthcare_rag/domain/`, `docs/safety-boundaries.md` |
| 0002 | Use one fail-closed sequential application flow | Accepted | `RagApplicationService` is the only production response lifecycle (policy -> routing -> retrieval -> generation -> exact-span validation -> render); dependency failures can only lower authority to `abstain`; the CLI renders only the final outcome. | `src/healthcare_rag/application/`, `src/healthcare_rag/bootstrap.py`, `src/healthcare_rag/cli/` |
| 0003 | Prefer a local deterministic baseline and optional model generation | Accepted | Default runtime is deterministic product routing, local BM25 over bundled chunks, and extractive exact-span answers - fully offline; OpenAI generation is optional behind the same typed port; no vector store, DI, or RAG framework is required. | `pyproject.toml`, `src/healthcare_rag/adapters/`, `src/healthcare_rag/retrieval/` |
| 0004 | Measured retrieval scope - accept BM25 with bounded query planning; reject chunking, dense, RRF, and CrossEncoder promotion | Accepted (consolidates and supersedes former 0004-0007) | Promoted profile `bm25-planned-v1`; structured chunking, dense retrieval, reciprocal-rank fusion, and CrossEncoder reranking were measured on the frozen reviewed suite and rejected (blocking-gate failures, critical-miss regressions, latency budget); evidence is preserved in `docs/evaluation.md`. | `src/healthcare_rag/retrieval/`, `evals/`, `docs/evaluation.md` |
| 0005 | Retain repository-owned deterministic eval orchestration | Accepted | Pydantic Evals was measured and rejected as the eval orchestrator (duplicated core, 11 extra locked packages, ~29x slower); the repository-owned deterministic eval core remains the single orchestration path. | `evals/` |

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
