# Architecture decision records

Accepted decisions for the repository, in chronological order. Read this
index first, then the record that covers the path you are about to change.
These four records are the complete current set.

| # | Title | Status | Decision (one line) | Affected paths |
| --- | --- | --- | --- | --- |
| 0001 | The healthcare boundary | Accepted | The product answers factual, non-personalized questions grounded in the shipped Lipitor/metformin/Luxturna monographs through five explicit dispositions; deterministic policy precedence (urgent, identifying data, prompt extraction, personalized, routing, answer) runs before any retrieval or generation; Luxturna never includes eligibility guidance. | `src/healthcare_rag/safety/`, `src/healthcare_rag/domain/`, `docs/safety.md` |
| 0002 | Retrieval and fallback | Accepted | Auto resolves pinned hybrid or Weaviate BM25, external or local FlashRank reranking, and provider or extractive generation once at startup; reference requires the full hybrid/provider path; selected-stage failures become typed abstentions, never silent skips. | `src/healthcare_rag/retrieval/`, `src/healthcare_rag/bootstrap.py`, `compose.yaml`, `docs/architecture.md`, `docs/operations.md` |
| 0003 | Repository-owned evaluation | Accepted | Reviewed datasets plus `evals/baseline.json` are one evidence unit; the fingerprint gate and blind holdouts are frozen; retrieval cases are benchmarks rather than authority gates. | `evals/`, `docs/evaluation.md` |
| 0004 | Runtime interfaces | Accepted | One `RagApplicationService` serves the CLI, the OpenAI-compatible HTTP transport (model `healthcare-rag-monograph-v1`, stateless, loopback), and the read-only MCP server with one outcome envelope and proven parity; the transport is policy-driven and not client-tunable. | `src/healthcare_rag/application/`, `src/healthcare_rag/cli/`, `docs/architecture.md` |

## Conventions

- Status is `Accepted` for every record above; superseded records are
  consolidated into the current set and their history lives in git.
- Changing a decision recorded in an ADR requires a new ADR and an update to
  this index; the recorded decision text itself is not edited retroactively.
