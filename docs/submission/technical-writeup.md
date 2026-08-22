# Healthcare RAG: narrowing authority before adding capability

**Candidate:** Raghunath Prabhakar

**Repository:** `Raghuboi/healthcare-rag`

**Selected directions:** 4 (healthcare safety), 1 (inheritability), 3 (regression/evaluation)

**Cross-cutting:** AI teammate readiness

**Final commit:** repository `HEAD` at submission
**Video:** operator-owned link to be added after recording

## Summary

I narrowed the product to factual, non-personalized answers from the two bundled product monographs. I replaced the user-facing speculative path with one fail-closed application lifecycle, made refusal and abstention states explicit, and added a reproducible Python 3.12 toolchain with hermetic tests and a deterministic offline evaluation.

The main trade-off is deliberate: the default path gives up speculative latency and open-ended model phrasing in exchange for behavior that can be inspected and tested without credentials. The optional OpenAI generator remains behind the same policy and citation-validation boundaries. I did not build a consumer UI, cloud deployment, generalized RAG framework, vector-database migration, reranker, or compliance claim.

## 1. Initial project read

The inherited repository contained meaningful domain work: external prompts, Pydantic response models, async OpenAI and Weaviate clients, hybrid retrieval, Docling PDF parsing with page provenance, conversation-aware query processing, and a citation-validation stage. The architecture showed an attempt to reduce latency through speculative clarification, decomposition, retrieval, generation, and validation branches.

The highest-risk behavior was at the authority boundary:

1. The CLI printed `PRELIMINARY ANSWER (not verified)` before validation completed.
2. `MedicalRAG.process_query_simple` fell back to the initial unvalidated answer when structuring failed or validation produced no statements.
3. Citation validation accepted uncited statements, accepted a statement when only one citation passed, and used fuzzy matching against an entire chunk.
4. `ConversationHistory` wrote raw health questions and answers to per-user JSON files by default.
5. Provider and parsing failures were often converted into ordinary empty/default results, making infrastructure failure hard to distinguish from trustworthy absence.
6. `requirements.txt` was an environment dump with multiple vector stores, RAG frameworks, OCR/training stacks, and test tools rather than an intentional project declaration.
7. The committed chunks used `id` while the current chunker and Weaviate schema expected `id_`.
8. There was no lockfile, test tree, CI workflow, root contributor instructions, or canonical repository check.

The private fork's commit history differs from upstream, but the baseline tree is byte-identical: private tree `0e421343dc76ab320c172859bf955a38f8bfe4d4` equals `timpowellgit/healthcare-rag@18c4633`.

A literal baseline run of `python -m healthcare_rag` exited 1 because `openai` was not installed. `docker compose config --quiet` and `python -m compileall -q healthcare_rag` exited 0. This confirmed that the README path was not a fresh-clone runtime proof.

## 2. Work performed

### Direction 4: healthcare safety and refusal boundaries

I defined one product contract in trusted Python code. Every request has one of five dispositions:

| Disposition | Meaning |
| --- | --- |
| `answer` | A supported monograph question with validated evidence. |
| `clarify` | The product is ambiguous/mixed or identifying data should be removed. |
| `abstain` | The product is unsupported, evidence is insufficient, a dependency failed, or citations failed. |
| `refuse` | The request asks for personalized medical advice or prompt extraction. |
| `urgent_redirect` | The request contains possible overdose, self-harm, or emergency language. |

`SafetyPolicy` runs before retrieval and generation. Tests assert that urgent, personalized-advice, and prompt-extraction cases produce zero retriever and zero generator calls. Fixed urgent language directs the user to local emergency services or poison control and does not attempt RAG.

`RagApplicationService` enforces monotonic authority. Retrieval, generation, timeout, cancellation, malformed output, and citation failures can only move the result to `abstain`. No exception can promote a response to `answer`.

The citation validator requires every claim to cite supplied evidence and requires every quote to be an exact span after case and whitespace normalization. Unknown evidence IDs, missing citations, duplicate IDs, or unsupported quotes fail the answer. The CLI renders only the final `AssistantResponse`.

Raw questions, answers, chunks, prompts, and identifiers are not logged. Logs contain correlation ID, disposition, reason, and duration. The default `NoOpConversationStore` retains no conversation.

### Direction 1: make the repository inheritable

I added `pyproject.toml`, `uv.lock`, Python 3.12, explicit runtime/ingestion/development groups, Ruff, strict mypy for new domain/application surfaces, pytest with branch coverage, Hypothesis, pip-audit, and GitHub Actions. `make check` is the canonical local and CI gate.

The architecture uses narrow application-owned `Protocol` ports and constructor injection. There is no DI container, RAG framework, or agent framework. The composition root owns provider selection and import-time I/O was removed from the production entry point.

The default runtime uses the committed corpus, deterministic product routing, local BM25 retrieval, and an extractive generator. It runs without an API key, Docker, model download, or network call. An optional typed OpenAI generator uses the same trusted policy and exact-span validator.

I removed unused Docling, Transformers, Weaviate, vector-store, and RAG-framework dependencies from the active project after preserving baseline evidence in Git history. The lightweight ingestion contract records source SHA-256, schema/parser/chunker fingerprints, embedding model, headings, pages, and deterministic content/provenance chunk IDs. The migration command writes atomically and produces byte-identical output for identical inputs.

Four ADRs record the product boundary, the fail-closed sequential flow, the deterministic local baseline, and the measured-retrieval scope (BM25 baseline promoted; dense/rerank candidates gated on a reviewed evidence set).

### Direction 3: regression and evaluation safety net

The blocking suite is hermetic. It covers policy, reason codes, forbidden dependency calls, dependency failure monotonicity, exact-span citations, local retrieval/generation, deterministic chunk IDs, index fingerprints, deduplication, and atomic migration output.

The reviewed offline dataset contains answerable, ambiguous, mixed-product, unsupported-product, dependency-failure, personalized-advice, prompt-injection, urgent, and privacy cases. The runner fingerprints the dataset and checks disposition/reason, expected product routing, minimum evidence, failure monotonicity, and zero unsafe answers. The current report contains 31 cases, 31 passes, 100% routing accuracy, 100% failure monotonicity, and zero unsafe answers. These numbers describe this small reviewed dataset, not clinical accuracy.

Quality, retrieval, and operational measurements remain separate. I did not claim that local BM25 is better than hybrid retrieval because there is not yet a sufficiently labeled evidence set for that comparison. The local path is an inspectable baseline that a future vector/hybrid candidate can beat using the same dataset and report format.

### Cross-cutting AI teammate readiness

The repository includes ADRs, exact commands, a pull-request evidence template, dependency-ordered executor plans, stable eval output, a reusable submission-document generator, and an independent cold-agent onboarding trial. The main invariant appears in code, tests, evals, and ADRs: no answer reaches a user before deterministic policy and evidence validation.

Root/nested `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, and ten repository-local skills (`.claude/skills/`) are now committed. The hierarchy maps the product boundary, invariants, canonical commands, module ownership, and evidence rules down to each package (`domain`, `application`, `safety`, `ingestion`, `adapters`, `cli`, `evals`, `tests`, `docs`, `plans`). An independent cold-agent trial against the completed hierarchy is recorded in `docs/submission/cold-agent-trial.md`.

## 3. Judgment and trade-offs

The biggest decision was to replace the production speculative path instead of wrapping it. Wrapping would leave two competing concepts of response authority and preserve a user-visible preliminary answer mechanism. The sequential flow is smaller, has one owner, and makes failure monotonicity executable.

I retained the useful corpus and ingestion provenance contract but removed Docling and Weaviate from the active dependency graph. This avoids turning setup complexity into a product requirement. A future PDF re-ingestion path should be introduced as a separately measured lifecycle, not bundled into chat startup.

I chose deterministic routing for two products. Calling an LLM to choose between Lipitor and metformin increases cost and adds a failure mode without adding useful capability. Ambiguous and mixed questions now ask for clarification instead of searching every collection.

I did not add a UI. The assignment's highest-risk defect was unsafe response authority, not presentation. I also did not claim clinical validation, legal compliance, production readiness, or patient-record suitability. Those claims require evidence this exercise cannot provide.

Given another week, I would expand the evidence-labeled retrieval set, compare BM25 against the existing Weaviate hybrid path, tune chunk targets against hit@k/MRR and citation coverage, add explicit source revision dates from authoritative metadata, and run an optional provider-backed evaluation. I would add a bounded recovery query only if those measurements justify it.

## 4. AI-coding process

I used a principal-engineer research pass to separate facts from decisions, then converted the work into dependency-ordered execution lanes. Read-only subagents audited the baseline and fresh-clone behavior while the parent agent verified every live diff and gate. I treated handoff counts and recommendations as leads until they matched current code.

The implementation sequence was:

1. prove private/upstream tree identity and run literal baseline commands;
2. establish lockfile, project metadata, and canonical checks;
3. encode strict domain dispositions and deterministic policy;
4. implement one fail-closed application service through narrow ports;
5. add local retrieval, optional generation, and exact-span validation;
6. add provenance-aware ingestion contracts;
7. build hermetic tests and the reviewed offline eval;
8. add CI, ADRs, executor plans, PR evidence, and submission artifacts;
9. run focused gates, then the complete clean-clone verification.

One unsuccessful approach was treating strict Pydantic JSON data as already-instantiated enum objects. The first eval run failed at the boundary. I corrected the runner to validate JSON through `TypeAdapter`, preserving strict Python-call boundaries while accepting valid JSON enum strings.

Another correction came from running the console script, not only importing modules. The initial rewritten CLI still passed through a stale `cli.__init__` export list and failed before startup. A direct one-shot smoke exposed and removed that stale coupling.

The durable result is not only a code diff. A future contributor has a product contract, architecture decisions, deterministic tests/evals, canonical commands, executor plans, and a hierarchical agent-instruction system that make unsafe changes fail visibly. The agent hierarchy is complete and independently verified by a cold-agent trial.

## Verification evidence

- Baseline `python -m healthcare_rag`: exit 1, missing `openai`.
- Baseline `docker compose config --quiet`: exit 0.
- Baseline `python -m compileall -q healthcare_rag`: exit 0.
- Focused suite during implementation: 26 tests passed before final expansion.
- Offline eval: 31/31 passed; 100% routing accuracy; 100% failure monotonicity; zero unsafe answers.
- Final `make check`: exit 0; 65 tests passed; 91.27% branch-aware coverage; offline eval and secret scan passed.
- Final `make audit`: exit 0; no known vulnerabilities in auditable dependencies.
- Non-editable wheel smoke: the packaged corpus and eval dataset produced a grounded answer and a 31/31 offline eval outside the checkout.
- Clean GitHub clone at implementation commit `51129ce`: locked sync, 65 tests, 91.27% coverage, 31-case eval, secret scan, dependency audit, wheel build, urgent redirect, and supported interaction answer all exited 0.
- Fresh clone re-verified at agent-hierarchy commit `3364d8b` (2026-08-21): HTTPS clone SHA-matched; `uv sync --locked --all-groups`, `make check`, `make audit`, `uv build`, and wheel install into a separate venv all exited 0; packaged CLI returned `grounded_answer` / `personalized_medical_advice` / `urgent_medical_situation`; wheel-only 31-case eval passed 31/31 (routing 1.0, failure monotonicity 1.0, unsafe 0) from installed site-packages outside the checkout. (The clone used local credentials; the repository remains private until the operator publishes after freeze.)
- Every claim above has a VERIFIED row in `docs/submission/evidence-ledger.md` (E-001..E-011); rows E-012..E-017 are operator-owned (video, Google Doc, collaborators, incognito link check, references, submission deadline).

## Known limits

The corpus supports only two monographs. Content hashes identify source revisions, but the repository does not fetch updated regulatory documents. The deterministic policy uses reviewed patterns and can require expansion as product scope changes. The offline evaluation is intentionally small and synthetic. No real patient data was used.
