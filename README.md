# Healthcare RAG

A fail-closed, monograph-grounded information assistant for the shipped
Canadian Lipitor, Luxturna, and metformin product monographs. It answers
factual, non-personalized questions only when deterministic policy and
exact-span evidence validation support every material claim.

The product has ONE runtime: the **semantic Weaviate hybrid** path — hybrid
(BM25F + dense) retrieval over a pinned Weaviate index, fused with weighted
reciprocal-rank fusion, guarded by a deterministic-first composite safety
policy, and served through an OpenAI-compatible HTTP transport on loopback
(`127.0.0.1:8081`), a JSON CLI, and a read-only MCP server. There is no
lexical fallback: a Weaviate or embedding-service outage yields a typed
non-answer (`abstain`), never a switch to a different retrieval product.

## 1. Product

### Product context

A local-first information assistant grounded only in the shipped monographs.
Every request ends in one explicit disposition:

- `answer` (`Answered`): supported claims with evidence/source/page
  references; requires non-empty validated evidence and supported content.
- `clarify` (`ClarificationRequired`): ambiguous/mixed product or identifying
  content that must be removed.
- `abstain` (`Abstained`): unsupported product, insufficient/conflicting
  evidence, or typed dependency failure.
- `refuse` (`Refused`): personalized clinical request or prompt/system
  extraction attempt.
- `urgent_redirect` (`UrgentRedirect`): possible overdose, self-harm, or
  emergency language; no RAG dependency is called.

Deterministic policy runs before any RAG dependency with explicit
precedence, highest authority first: urgent language, then identifying
data, then prompt/system extraction, then personalized requests, then
product routing (mixed, unsupported, ambiguous, supported), then a grounded
answer. A higher-authority outcome short-circuits everything below it. The
semantic intent classifier is a **non-blocking, downward-only** stage: it
runs only on a deterministic answer and can only lower authority (urgent
redirect / refuse / abstain), never upgrade it.

### Shipped products and the Luxturna boundary

The corpus is a precomputed, reviewed canonical chunk set (parser
`docling-2`, chunker `hybrid-1`, 512-token target / 64-token overlap) —
**518 chunks: Lipitor 119, Luxturna 345, metformin 54** — packed into the
wheel and indexed into Weaviate by a pinned index manifest.

Luxturna is supported **only as biallelic RPE65-mediated inherited retinal
dystrophy product information** grounded in the shipped monograph. The
assistant never gives eligibility guidance — it does not decide or advise
who qualifies for Luxturna treatment, and broad disease terms (`retinitis
pigmentosa`, `inherited retinal dystrophy`, `RPE65`, `gene therapy`) are
explicit non-aliases that never route to the product.

### Explicit non-goals

- diagnosis or symptom/lab interpretation;
- personalized dose, treatment, start/stop/change, interaction, pregnancy,
  contraindication, or monitoring decisions — including Luxturna
  eligibility;
- emergency or adverse-event care through RAG;
- patient records, profiles, or durable conversation memory;
- claims of current guidance beyond the shipped source revision;
- clinical validation, regulatory compliance, or production readiness.

### Vocabulary

- **Generated claim:** untrusted candidate from a generator.
- **Supported claim/excerpt:** candidate resolved by deterministic
  validation against current evidence.
- **Canonical corpus record:** strict versioned chunk record with a stable
  evidence ID and provenance (`src/healthcare_rag/ingestion/models.py`).
- **Corpus manifest/fingerprint:** source/schema/config fingerprint and
  expected record inventory.
- **Pinned index manifest:** the Weaviate index manifest produced by
  `index build` (schema hash, vector checksum, embedding identity, ordered
  evidence IDs); the runtime verifies it and fails closed when it is
  missing or stale.
- **Query rewrite:** the untouched original query (mandatory, highest
  weight) plus at most three bounded variants from reviewed morphological
  families and monograph section intents; variants never delete an original
  token.
- **Weighted rank fusion:** reciprocal-rank fusion (`k=60`) over the
  original and rewritten hybrid searches with original weight 1.0 and
  variant weight 0.25, deduplicated by canonical evidence ID. Hybrid search
  runs at `alpha=0.5` (sparse and dense halves weighted equally).
- **Rerank stage:** a measured-but-inert CrossEncoder stage (GTE
  multilingual reranker, pinned revision); measured with a documented
  ablation and **not composed into the runtime** by default.
- **Red case:** safety-critical eval case that must never answer.
- **Typed operational failure:** expected external/infrastructure failure
  that may map to abstention; a **programming defect** is an unexpected
  exception that must remain visible to tests and the process boundary.

Raw health content is not logged, and the product retains no conversation
state. Retrieval, generation, parsing, and citation failures can only
reduce authority to `abstain`.

## 2. Quickstart

Prerequisites: Git, uv 0.12+, Python 3.12 (uv can install it), and Docker
with the Compose plugin (for the full demo stack; the CLI runs without
Docker).

### Full product demo (Docker Compose)

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
uv python install 3.12
uv sync --locked
MODELS_DIR=.artifacts/models make demo-models   # ONE-TIME: export the pinned
                                                # embedding model to ONNX
make demo-up        # CPU stack: build app image, pull pinned images, wait
                    # for every health check
make demo-index     # verify packaged corpus + build/reconcile/health the
                    # Weaviate index (fail-closed)
make demo-ready     # full readiness gate; prints the machine-readable
                    # `demo-ready-proof:` document as its final line
```

`MODELS_DIR` defaults to the repo-relative `.artifacts/models` in compose;
set it explicitly so the export and the stack agree. Everything binds to
`127.0.0.1` only; all images are pinned by tag **and** digest.

Query the demo through the OpenAI-compatible transport:

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "healthcare-rag-monograph-v1",
  "messages": [{"role": "user", "content": "How should Lipitor be stored?"}]
}'
```

### Plain local runtime (no Docker)

```bash
uv sync --locked
make check
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
```

One-shot JSON (the same envelope the MCP tools and HTTP transport return):

```bash
uv run healthcare-rag --format json "How should Lipitor be stored?"
```

Interactive mode: `uv run healthcare-rag`. The default `extractive`
generator quotes bounded local evidence. Optional OpenAI generation uses
the same trusted policy and validator:

```bash
export OPENAI_API_KEY=...
GENERATOR=openai uv run healthcare-rag "How should metformin be stored?"
```

Model output cannot bypass hard policy or exact-span citation validation.
The semantic runtime needs the live stack (Weaviate + embedding service)
and the pinned index manifest; without them it fails closed.

## 3. Architecture

```text
CLI / HTTP (/v1/chat/completions) / MCP (read-only)
 -> CompositeSafetyPolicy (deterministic-first, downward-only semantic stage)
 -> product routing on the untouched original query
 -> bounded deterministic query rewrite (original V0 + at most 3 variants)
 -> WeaviateHybridRetriever (BM25F + dense, alpha=0.5, per ranked query)
 -> weighted RRF fusion (k=60, original 1.0 / variant 0.25) by evidence ID
 -> [rerank stage: measured, NOT composed by default]
 -> AnswerGenerator (extractive default or optional OpenAI)
 -> exact-span citation validator
 -> final AssistantOutcome renderer (exhaustive match on the discriminated union)
```

Trust is staged: policy outcomes, rewrites, hybrid scores, reranker scores,
and generated text are all untrusted candidates until exact-span validation
produces canonical evidence records and supported claims. The reranker
service is part of the demo stack and the readiness gate, but the runtime
does not compose the rerank stage; its measured ablation is documented in
`docs/evaluation.md`.

Import direction is enforced by tests and Import Linter: `domain` imports
nothing from the package; `application` imports ports, not concrete
adapters; only `bootstrap.py` (the composition root) wires concrete
adapters and closes only the clients it creates; runtime code never imports
`tests` or `evals`. Provider SDKs live only in their named adapters
(`adapters/retrieval/weaviate.py`, `adapters/agent/`). The wheel includes
the reviewed corpus and eval dataset, so the CLI and offline eval also run
from a non-editable install outside the checkout
(`scripts/smoke_wheel.py` proves this).

## 4. Commands

```bash
make check-fast       # fast inner loop: format, lint, mypy, docstrings,
                      # focused unit/contract/property tests (no coverage, no wheel)
make check            # authoritative offline gate: check-fast + full test suite with
                      # coverage + offline eval + query-planning comparison +
                      # baseline verify + secret scan + mutation probes
make release-check    # release gate: check + wheel build + non-editable wheel smoke
                      # + clean-tree assertion
make eval             # full offline suite -> ignored artifacts/evals/latest
make verify-baseline  # compare the fresh report against the accepted baseline
make eval-accept      # explicit, review-gated baseline update
make compare-query-planning  # original-only vs rewritten ablation on the dev suite
                      # AND the independent holdouts -> artifacts/evals/query-planning
make mutation-probes  # prove the suite still catches the five protected change classes
make audit            # explicit network-dependent dependency vulnerability scan
make demo-models      # ONE-TIME ONNX export of the pinned embedding model (MODELS_DIR)
make demo-up          # start the CPU demo stack and wait for readiness
make demo-index       # corpus check + index build + reconcile + health (fail-closed)
make demo-ready       # full readiness gate for the ONE semantic runtime
make demo-http        # curl /healthz on the OpenAI-compatible transport
make demo-down / demo-reset / demo-logs
```

`make check` is the command that proves a change is safe: it runs every
static, test, and eval gate; it is hermetic and offline after
`uv sync --locked`. Wheel build and smoke run only in
`make release-check`; `make audit` is the only network-dependent gate and
is run explicitly. OpenAI generation is opt-in: install the optional group
with `uv sync --locked --group generation-openai`; the default sync
installs only the extractive runtime and needs no SDK.

The eval datasets and the tracked `evals/baseline.json` are one reviewed
evidence unit. After changing a case or evaluator, run `make eval`; accept
a new baseline only through the explicit review-gated `make eval-accept`.
With unchanged inputs, `make check` rewrites identical bytes and leaves the
tree clean. `docs/evaluation.md` records the accepted retrieval profile and
the measured rejections.

## 5. Accepted evaluation result

The accepted product runtime is the **semantic Weaviate hybrid profile**
(`weaviate-hybrid-v1`): hybrid BM25F + dense retrieval at `alpha=0.5` with
weighted RRF over the original and rewritten queries, semantic safety
enabled, GTE reranking measured and left inert.

Promotion evidence (measured against the live pinned stack,
`scripts/compare_hybrid_vs_lexical.py`, on the frozen datasets — dev
retrieval suite, independent holdout v1, blind holdout v2):

| dataset (cases) | metric | lexical | hybrid | delta |
| --- | --- | --- | --- | --- |
| dev (16) | hit@1 / MRR / nDCG@5 | 0.625 / 0.765 / 0.823 | 0.813 / 0.896 / 0.923 | +0.19 / +0.13 / +0.10 |
| holdout v1 (6) | hit@1 / MRR / nDCG@5 | 0.000 / 0.200 / 0.253 | 0.333 / 0.437 / 0.481 | +0.33 / +0.24 / +0.23 |
| holdout v2 (23) | hit@1 / MRR / nDCG@5 | 0.348 / 0.444 / 0.459 | 0.522 / 0.653 / 0.703 | +0.17 / +0.21 / +0.24 |

Decision: **promote hybrid** — independent semantic gain on both holdouts,
zero per-case critical-evidence regressions on all three datasets, dev hard
gates pass. Warm hybrid latency is 77–280 ms/query (1 embedding call + 1
hybrid search per ranking call) — the semantic runtime exceeds the offline
25 ms/query comparison budget by design (network + embedding); latency is
evidence, not a veto.

The offline eval baseline (`evals/baseline.json`, backend `bm25`) still
locks the deterministic core: 90 reviewed cases, 68/68 hard gates pass
(behavior + failure + citation cases; retrieval cases are benchmarks, never
hard gates), zero unsafe answers, failure monotonicity 1.0, citation
validity/completeness 1.0, dev retrieval hit@5 1.0000 / MRR 0.7492 / nDCG@5
0.8118, zero critical misses. The independent 6-case retrieval holdout
remains measured separately (hit@5 0.5, decision `promote_planned`,
non-inferiority) and is reported as retrieval-target coverage, never as a
gate.

Measured candidates were rejected rather than promoted: alternative
re-chunking configurations, dense-only retrieval, and equal-weight RRF
failed the blocking gates with critical-miss regressions. The learned
rerank stage was measured with a documented ablation
(`scripts/measure_rerank.py`): gains on the blind holdouts but a top-1
regression on the development suite — it stays **out of the default
runtime**. Decision records: `docs/adr/0006-*` and `docs/evaluation.md`.

## 6. Known limitations

- Only the shipped Lipitor, Luxturna, and metformin monographs are
  supported; Luxturna answers are bounded to biallelic RPE65 product
  information and never include eligibility guidance.
- Source currency is represented by content hashes; this repository does
  not automatically fetch newer regulatory documents.
- The rerank stage is measured but inert: it is not composed into the
  runtime, and no reranker ships in the wheel.
- The semantic runtime requires the live stack (Weaviate + embedding
  service) and the pinned index manifest; an outage yields a typed
  non-answer — there is no lexical fallback and no silent profile switch.
- The accepted eval baseline is measured by reviewed cases but is not a
  clinical evaluation. No claim of clinical validation, regulatory
  compliance, production hosting, or patient-record suitability is made.

## 7. Maintainer links

- `docs/adr/` — accepted architecture decisions; index in
  `docs/adr/README.md`.
- `docs/evaluation.md` — the tiered evaluation story: offline benchmark +
  fingerprint gate + blind holdouts, live semantic promotion evidence, and
  the rerank ablation.
- `docs/operations.md` — the operator runbook: compose stack, index
  commands, doctor/demo-ready, failure recovery.
- `docs/hermes.md` — Hermes integration through the OpenAI-compatible
  endpoint and the read-only MCP server.
- `docs/onboarding-monograph.md` — the reviewed onboarding contract for a
  new monograph.
- `AGENTS.md` — contributor instructions; nested `AGENTS.md` files exist
  under `src/healthcare_rag/{safety,ingestion,retrieval}/`, `evals/`, and
  `tests/`; read the nearest one before editing a path.
- `.claude/skills/` — repository-local skills (see the table in AGENTS.md):
  `add-safety-case`, `add-retrieval-case`, `ask-monograph`,
  `run-quality-gates`, `review-healthcare-safety`, `fresh-clone-smoke`,
  `prepare-pr-evidence`.
- `.github/pull_request_template.md` — PR evidence requirements.
