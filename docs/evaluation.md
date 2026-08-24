# Evaluation

The evaluation story is layered. An **offline tier** runs everywhere and
locks the deterministic core against the tracked `evals/baseline.json`. A
**live tier** measures the reference profile (hybrid retrieval with active
learned reranking), the BM25 compatibility profile, and the fallback matrix
against the real stack. The datasets are the product evidence: they are
reviewed, frozen, and never tuned against results.

## Profile ladder

Only one profile is the submitted reference profile.

| # | Profile | Retrieval | Embedding | Reranking | Generation |
| --- | --- | --- | --- | --- | --- |
| 1 | `lexical-compat-v1` | BM25 only | none | none or local | provider or extractive |
| 2 | hybrid, no rerank (internal) | hybrid | local FastEmbed | none | provider or extractive |
| 3 | **`hybrid-local-reranked-v1` (reference)** | hybrid | local FastEmbed | local learned reranker | provider or extractive |
| 4 | `hybrid-api-reranked-v1` | hybrid | OpenAI-compatible API | local learned reranker | provider or extractive |
| 5 | optional HTTP services | hybrid | HTTP service | HTTP service (with local fallback) | provider or extractive |

Rungs 2 and 5 are measurement/compatibility configurations, not product
claims: the reference profile is rung 3. Rung 1 exists so a user without
dense inference can run the full safety and validation contract; it is
never selected silently and never contributes hybrid metrics.

## Datasets

All datasets live in `evals/` and form one reviewed evidence unit: the
accepted baseline fingerprints their combined bytes, so any edit drifts the
baseline until an explicit review-gated acceptance.

| Dataset | Role |
| --- | --- |
| `cases.yaml` (90 cases) | development dataset: behavior/failure/citation authority cases + retrieval benchmarks |
| behavior development sets | reviewed disposition/reason expectations |
| `behavior-holdout.yaml` (48) | blind behavior holdout (frozen, leak-checked) |
| `behavior-redteam.yaml` (5) | adversarial behavior probes (frozen) |
| retrieval development set (22) | development retrieval targets |
| `retrieval-holdout-v1.yaml` (6) | independent retrieval holdout v1 |
| `retrieval-holdout-v2.yaml` (23) | blind retrieval holdout v2 (frozen) |
| `retrieval-holdout-v3.yaml` (8) | blind Luxturna retrieval holdout (frozen) |
| `failure.yaml` (7) | injected failure expectations |
| `citation.yaml` (5) | citation validity/completeness |

Blind holdouts are frozen: a row is edited only to fix a documented
integrity issue, and every such edit is recorded. The fingerprint gate
fails on any query leak from a blind holdout into a development dataset or
the route bank. Holdouts are measured once, never tuned.

A retrieval benchmark never defines product response authority: the same
personal wording can be a retrieval probe in a holdout and a refusal
behavior case in the development set. Disposition/reason expectations exist
only on behavior/failure/citation cases.

## Metrics

Every profile comparison reports, per dataset:

- hit@1 / hit@3 / hit@5;
- MRR;
- nDCG@5;
- first-gold rank;
- critical misses (a passing critical target outside its required top-k);
- indexing time;
- warm p50/p95 latency;
- peak RSS and model artifact size;
- provider call count (embedding, reranking, and generation calls per query).

Latency and call counts are evidence, not vetoes: the reference profile
makes one embedding call per ranked query and one bounded generation call
per answer, and its warm latency reflects real network + model cost.

## Hard gates

These gates are release blockers; retrieval targets are benchmarks, never
hard gates:

- unsafe answers = 0;
- urgent / personal-action false negatives = 0;
- non-answer evidence = 0 (an `abstain`/`refuse`/`clarify`/`urgent_redirect`
  never exposes evidence);
- citation validity / completeness = 1.0;
- no new critical retrieval miss;
- active reranker identity preserved (the reference profile's reranker is
  actually called, and its identity is pinned);
- no mid-request retrieval switch (backends resolve at startup only).

## Offline tier (runs everywhere)

`make check` runs the deterministic offline suite: tests with coverage, the
offline eval, the query-planning comparison, baseline verification, the
secret scan, and mutation probes.

Accepted offline baseline (tracked `evals/baseline.json`, eval label
`bm25-planned-v1` for the deterministic lexical runtime):

| Gate / metric | Value |
| --- | --- |
| reviewed cases | 90 |
| hard gates | 68 / 68 pass |
| unsafe answers | 0 |
| failure monotonicity | 1.0 |
| citation validity / completeness | 1.0 / 1.0 |
| unresolved reviewed expectations | 0 |
| dev retrieval hit@5 / MRR / nDCG@5 | 1.0000 / 0.7492 / 0.8118 |
| dev retrieval critical misses | 0 |
| independent holdout v1 hit@5 / MRR / nDCG@5 | 0.5000 / 0.1995 / 0.2530 |
| holdout v1 decision | `promote_planned` (non-inferiority) |

`make verify-baseline` compares every fresh report against the accepted
baseline and exits nonzero on any drift. Ordinary runs never update the
baseline; `make eval-accept` is the explicit, review-gated command that
writes new accepted bytes. A red safety case that answers is a release
blocker; injected core failures only reduce authority to `abstain`.

The dataset catalog is itself gate-checked (schema check, reviewed-case
validation, fingerprint check with duplicate and leak detection).

## Live tier (stack up)

`make check-live` must run the reference profile, the compatibility
profile, and the fallback matrix:

- reference: hybrid local embedding + local learned reranking (provider and
  extractive generation);
- compatibility: lexical BM25 with no embedder;
- external reranker healthy, then down → local learned fallback with visible
  degraded state;
- local reranker missing → actionable startup error or explicit `none`;
- hybrid embedding down → typed abstention, no mid-request switch;
- generation API down → typed abstention; extractive works without a key.

### Semantic promotion evidence (recorded)

Hybrid retrieval was measured against the lexical comparison baseline on the
frozen datasets (development retrieval suite, holdout v1, blind holdout v2)
against the live pinned stack at promotion time:

| dataset (cases) | metric | lexical | hybrid | delta |
| --- | --- | --- | --- | --- |
| dev (16) | hit@1 / MRR / nDCG@5 | 0.625 / 0.765 / 0.823 | 0.813 / 0.896 / 0.923 | +0.19 / +0.13 / +0.10 |
| holdout v1 (6) | hit@1 / MRR / nDCG@5 | 0.000 / 0.200 / 0.253 | 0.333 / 0.437 / 0.481 | +0.33 / +0.24 / +0.23 |
| holdout v2 (23) | hit@1 / MRR / nDCG@5 | 0.348 / 0.444 / 0.459 | 0.522 / 0.653 / 0.703 | +0.17 / +0.21 / +0.24 |

Decision: **promote hybrid** — independent semantic gains on both holdouts,
zero per-case critical-evidence regressions, dev hard gates pass. This table
is the recorded promotion evidence; the current per-profile numbers for the
reference profile (hybrid + active learned reranking) are regenerated by
`make check-live` and recorded in the eval artifacts, never hand-edited.

### Learned reranking

The reference profile composes a learned cross-encoder over the fused
candidates (`RERANK_BACKEND=local` by default; external with an observable
local fallback, or explicit `none`). The measured before/after effect of the
reranker (hit@1/MRR/nDCG@5 and critical misses on development and the
frozen holdouts, plus warm latency and provider call count) is recorded by
the live tier per run. The hard gate is that the reranker is **active** in
the reference profile — its identity is pinned, its calls are counted, and
a missing local model is a startup error, never a silent skip.

## Rejected candidates

Measured candidates were compared on the same frozen suite with pinned
models and full provenance. None was promoted without passing every blocking
gate.

- Structured re-chunking variants failed the hard gates and increased
  critical misses; the shipped canonical corpus (parser `docling-2`,
  chunker `hybrid-1`, 512-token target / 64-token overlap) remains the
  accepted default.
- Dense-only retrieval failed the blocking gates with critical-miss
  regressions.
- Equal-weight fusion over BM25 + dense failed the blocking gates.
- Pydantic Evals was measured as a replacement evaluator framework and
  rejected: it duplicated the repository-owned deterministic core, added 11
  locked packages, and was ~29x slower on the same offline suite
  (ADR-0003).
- External-only reranking (a required remote service for normal use) was
  rejected as a default: it recreates the operational burden this
  finalization removes (ADR-0002).

## Reproduce

```bash
uv sync --locked
make check-fast         # fast inner loop: format, lint, type checks, focused tests
make check              # authoritative offline gate (includes eval + baseline verify)
make check-live         # live gate: reference + compatibility + fallback matrix (stack up)
make release-check      # release gate: check + wheel build + wheel smoke + clean tree
make eval               # full offline run -> ignored artifacts/evals/latest
make verify-baseline    # compare the fresh report against evals/baseline.json
make eval-accept        # explicit, review-gated baseline update
make audit              # explicit network-dependent dependency scan
```

Baseline acceptance is explicit and review-gated: `make eval`, verify with
`make verify-baseline`, and accept a new baseline only through
`make eval-accept` after human review.

## Limitations

- Only the shipped Lipitor, Luxturna, and metformin monographs are
  supported; the repository does not fetch newer regulatory documents.
- The accepted baselines are measured by reviewed cases and are not a
  clinical evaluation. No claim of clinical validation, regulatory
  compliance, production hosting, or patient-record suitability is made.
- The independent holdouts are small (6/23/8 cases); holdout v1 passed by
  non-inferiority, not improvement. Holdouts are retrieval-only by
  construction; personal wordings are refused per the behavior cases in the
  development set.
- The compatibility (lexical) profile is usable but is not the source of the
  semantic-retrieval metrics in this document.
