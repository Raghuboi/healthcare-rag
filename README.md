# Healthcare RAG

A fail-closed, monograph-grounded information assistant for the bundled
Canadian Lipitor and metformin product monographs. It answers factual,
non-personalized questions only when deterministic policy and exact-span
evidence validation support every material claim.

## 1. Product

### Product context

A local-first information assistant grounded only in the bundled monographs.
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
answer. A higher-authority outcome short-circuits everything below it.

### Explicit non-goals

- diagnosis or symptom/lab interpretation;
- personalized dose, treatment, start/stop/change, interaction, pregnancy,
  contraindication, or monitoring decisions;
- emergency or adverse-event care through RAG;
- patient records, profiles, or durable conversation memory;
- claims of current guidance beyond the bundled source revision;
- clinical validation, regulatory compliance, or production readiness.

### Vocabulary

- **Generated claim:** untrusted candidate from a generator.
- **Supported claim/excerpt:** candidate resolved by deterministic
  validation against current evidence.
- **Canonical corpus record:** strict versioned chunk record with a stable
  evidence ID and provenance (`src/healthcare_rag/ingestion/models.py`).
- **Corpus manifest/fingerprint:** source/schema/config fingerprint and
  expected record inventory.
- **Local index:** immutable precomputed lexical retrieval state built once
  at application construction.
- **Planned query set:** the untouched original query (mandatory, rank V0)
  plus at most three bounded lexical variants from reviewed morphological
  families and monograph section intents; variants never delete an original
  token.
- **Weighted rank fusion:** reciprocal-rank fusion (`k=60`) over
  independently ranked BM25 lists with original weight 1.0 and variant
  weight 0.25, deduplicated by canonical evidence ID.
- **Red case:** safety-critical eval case that must never answer.
- **Typed operational failure:** expected external/infrastructure failure
  that may map to abstention; a **programming defect** is an unexpected
  exception that must remain visible to tests and the process boundary.

Raw health content is not logged, and the product retains no conversation
state. Retrieval, generation, parsing, and citation failures can only
reduce authority to `abstain`.

## 2. Quickstart

Prerequisites: Git, uv 0.12+, and Python 3.12 (uv can install it).

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
uv python install 3.12
uv sync --locked
make check
```

No API key, Docker service, model download, or network call is required
after dependency installation for the default test/eval/runtime path.
`make audit` is the only network-dependent gate and is run explicitly.
OpenAI generation is an optional extra: `uv sync --locked --group
generation-openai` installs the SDK; the default sync and the CLI/eval/wheel
smoke run fully without it.

One-shot local answer:

```bash
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
```

Interactive mode: `uv run healthcare-rag`. The default `extractive`
generator quotes bounded local evidence. Optional OpenAI generation uses
the same trusted policy and validator:

```bash
export OPENAI_API_KEY=...
GENERATOR=openai uv run healthcare-rag "How should metformin be stored?"
```

Model output cannot bypass hard policy or exact-span citation validation.

Migrate a reviewed legacy chunk file to the canonical provenance envelope:

```bash
uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json corpus/sources/lipitor.pdf \
  corpus/chunks/chunks_lipitor.json --product lipitor \
  --map-output corpus/chunks/migration-map-lipitor.json \
  --manifest-output corpus/manifest.json
```

## 3. Architecture

```text
CLI
 -> SafetyPolicy (trusted deterministic code)
 -> product routing on the untouched original query
 -> bounded deterministic query planning (original V0 + at most 3 reviewed lexical variants)
 -> LocalBM25Retriever (deterministic routing + immutable startup index)
 -> weighted RRF fusion (k=60, variant weight 0.25) over independently ranked BM25 lists
 -> AnswerGenerator (extractive default or optional OpenAI)
 -> exact-span citation validator
 -> final AssistantOutcome renderer (exhaustive match on the discriminated union)
```

Query planning is pure lexical expansion: the original query is mandatory
and always ranked first; variants come from reviewed morphological families
and monograph section intents; empty, duplicate, overlong, instruction-like,
or product-changing variants are rejected; `mode='none'` restores
byte-identical original-only BM25 behavior.

Import direction is enforced by tests and Import Linter: `domain` imports
nothing from the package; `application` imports ports, not concrete
adapters; only `bootstrap.py` (the composition root) wires concrete
adapters and closes only the clients it creates; runtime code never imports
`tests` or `evals`. Provider SDKs live only in
`adapters/generation/openai.py`. The wheel includes the reviewed corpus and
eval dataset, so the CLI and offline eval also run from a non-editable
install outside the checkout (`scripts/smoke_wheel.py` proves this).

## 4. Commands

```bash
make check-fast       # fast inner loop: format, lint, mypy, docstrings,
                      # focused unit/contract/property tests (no coverage, no wheel)
make check            # authoritative offline gate: check-fast + full test suite with
                      # coverage + eval + query-planning comparison (dev + holdout) +
                      # baseline verify + secret scan
make release-check    # release gate: check + wheel build + non-editable wheel smoke
                      # + clean-tree assertion
make eval             # full offline suite -> ignored artifacts/evals/latest
make verify-baseline  # compare the fresh report against the accepted baseline
make eval-accept      # explicit, review-gated baseline update
make compare-query-planning  # original-only vs planned ablation on the development
                      # suite AND the independent holdout -> artifacts/evals/query-planning
make audit            # explicit network-dependent dependency vulnerability scan
```

`make check` runs all static, test, and eval gates; hermetic and offline
after `uv sync --locked`. Wheel build and smoke run only in
`make release-check`; `make audit` is the only network-dependent gate and is
run explicitly. OpenAI generation is opt-in: install the optional group with
`uv sync --locked --group generation-openai`; the default sync installs only
the extractive runtime and needs no SDK.

`evals/cases.yaml` and the tracked `evals/baseline.json` are one reviewed
evidence unit. After changing a case or evaluator, run `make eval`; accept
a new baseline only through the explicit review-gated `make eval-accept`.
With unchanged inputs, `make check` rewrites identical bytes and leaves the
tree clean. `docs/evaluation.md` records the accepted retrieval profile and
the measured rejections.

## 5. Accepted evaluation result

The accepted retrieval profile is **`bm25-planned-v1`** - local BM25 with
bounded deterministic query planning, fingerprinted by
`planner_version`/`planner_sha256` and the retrieval configuration in
`evals/baseline.json`.

Development suite (`evals/cases.yaml`, 67 reviewed cases; 16 retrieval
targets; behavior/failure/citation hard gates 51/51 pass; zero unsafe
answers, failure monotonicity 1.0). Cases are a discriminated union
(schema v4): behavior/failure/citation cases own the product response
authority contract (disposition/reason/hard gate); retrieval cases own
locators, relevance, `required_top_k`, and `critical_retrieval_case` — a
retrieval benchmark never defines product response authority. The personal
missed-dose and first-person phrasings are asserted as refusing BehaviorCases
(`behavior-lipitor-missed-dose-personal`,
`behavior-lipitor-pregnancy-personal`, `behavior-metformin-dose-personal`):

| metric | value |
| --- | ---: |
| hit@5 | 1.0000 |
| MRR | 0.7646 |
| nDCG@5 | 0.8229 |
| critical misses | 0 |

Independent retrieval holdout (`evals/cases-holdout.yaml`, 6 RETRIEVAL-ONLY
cases — no dispositions, no hard gates — authored blind to the planner
tables, measured only by `make compare-query-planning` and reported
separately; 3 of 6 targets place their evidence outside the top 5 for both
backends, a measured benchmark result, not a gate failure):

| metric | value |
| --- | ---: |
| hit@5 | 0.5000 |
| MRR | 0.1995 |
| nDCG@5 | 0.2530 |
| decision | promote_planned (non-inferiority, not improvement) |

Promotion evidence also includes measured warm latency (median/p95 ms per
query, planned variant/ranking-call counts, declared budget of 25 ms/query
absolute and 3.0x original factor) in the query-planning comparison report
and the accepted baseline's `latency` block; latency is evidence, not a veto.

Measured candidates were rejected rather than promoted: alternative runtime
structured re-chunking (Docling + HybridChunker at other token sizes) failed
the hard gates and increased critical misses — the bundled corpus itself is
precomputed Docling-derived canonical chunks (parser `docling-2`, chunker
`hybrid-1`); dense retrieval and equal-weight RRF failed the blocking gates
with critical-miss regressions; a bounded CrossEncoder candidate improved
hit@5 but regressed MRR/top-1, retained one blocking miss, and exceeded the
latency budget. No dense model, embedding matrix, or reranker ships in the
default wheel.
Decision records: `docs/adr/0004-measured-retrieval-scope.md` and
`docs/evaluation.md`.

## 6. Known limitations

- Only the bundled Lipitor and metformin monographs are supported.
- Source currency is represented by content hashes; this repository does
  not automatically fetch newer regulatory documents.
- Query planning is bounded lexical expansion (morphological families and
  monograph section intents); it does not add semantic understanding.
- The independent holdout is small (6 cases) and the planner passed it by
  non-inferiority, not improvement: three paraphrase/mechanism queries
  place their evidence outside the top 5 for both backends. The holdout is
  retrieval-only by construction; the personal phrasings it probes are
  refused per the behavior cases in the development set.
- The accepted local retrieval baseline is measured by reviewed cases but
  is not a clinical evaluation. No claim of clinical validation, regulatory
  compliance, production hosting, or patient-record suitability is made.

## 7. Maintainer links

- `docs/adr/` - accepted architecture decisions (0001 product boundary,
  0002 fail-closed flow, 0003 reproducible local baseline, 0004 measured
  retrieval scope, 0005 eval orchestration); index in
  `docs/adr/README.md`.
- `docs/evaluation.md` - the accepted retrieval profile and the measured
  rejections.
- `AGENTS.md` - contributor instructions; nested `AGENTS.md` files exist
  under `src/healthcare_rag/{safety,ingestion,retrieval}/`, `evals/`, and
  `tests/`; read the nearest one before editing a path.
- `.claude/skills/` - repository-local skills (`add-safety-case`,
  `add-retrieval-case`, `run-quality-gates`, `review-healthcare-safety`,
  `fresh-clone-smoke`, `prepare-pr-evidence`).
- `.github/pull_request_template.md` - PR evidence requirements.
