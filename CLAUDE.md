# Claude Code pointer

Read and follow `AGENTS.md` first; it is the authoritative contributor
instruction file for this repository.

Before touching any path, discover the nearest nested `AGENTS.md` (from the
root down to each target directory) and the accepted ADRs in `docs/adr/`
(four records: healthcare boundary, retrieval and fallback, evaluation
ownership, runtime interfaces). Repository-local skills live in
`.claude/skills/` and are loadable by name (`run-quality-gates`,
`add-eval-case`, `rehearse-demo`, `safety-review`).

This repository is computational product-safety work: never weaken a
disposition, reason code, or proof to make a gate pass, and never log raw
health content or identifiers. The product runs as a host Python
application with Weaviate in Docker; the reference profile uses hybrid
retrieval with an active learned reranker, and the auto profile degrades
visibly at startup — never mid-request.
