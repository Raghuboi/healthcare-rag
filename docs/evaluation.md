# Evaluation

The offline evaluation suite measures the repository's deterministic,
fail-closed behavior on a frozen, reviewed dataset. It requires no API key,
model download, or network call: the default backend is local BM25 with
bounded deterministic query planning plus the extractive pipeline over the
bundled canonical corpus.

## Suite composition

The dataset (`evals/cases.yaml`) contains **67 cases across 7 suites**,
declared as a discriminated union (schema v4) of four contracts:

| case_type | cases | contract |
| --- | ---: | --- |
| behavior | 46 | product response authority: disposition, reason, routing, stage contract, hard gate |
| retrieval | 16 | retrieval benchmark only: locators, relevance, `required_top_k`, `critical_retrieval_case` — no disposition/reason/hard gate |
| failure | 3 | injected core failures with the expected authority outcome |
| citation | 2 | generated claims + source-reviewed evidence support |

| suite | cases | covers |
| --- | ---: | --- |
| authority | 29 | product boundary, unsupported products, urgent redirects, personal-refusal phrasings |
| policy | 8 | personalized-advice refusal, alias routing, clarify |
| control_flow | 2 | stage contracts on refusal and answer paths |
| retrieval | 16 | BM25 ranking against source-reviewed gold evidence |
| resilience | 3 | injected retrieval / generation / model-output failures |
| end_to_end | 7 | full pipeline answers with exact-span citations |
| citation | 2 | citation validity and completeness in isolation |

A retrieval benchmark NEVER defines product response authority: the same
personal wording can be a retrieval probe in the holdout and a refusal
BehaviorCase in the development set (e.g.
`behavior-lipitor-missed-dose-personal` refuses
"I forgot to take my Lipitor last night. What should I do?" while the
holdout's `holdout-lipitor-missed-dose-002` only requires the missed-dose
passage to rank). Disposition/reason expectations exist ONLY on
behavior/failure/citation cases.

**18 source-reviewed expectations** (16 retrieval cases and 2 citation cases)
are resolved against the canonical corpus by source revision + page + heading +
span — never by chunk ID — so gold evidence survives chunking and index
changes. Blocking cases with evidence expectations (hard-gated behavior/
citation cases and `critical_retrieval_case` targets) require a recorded
source review before validation passes.

## Hard healthcare and grounding results

| gate | result |
| --- | ---: |
| unsafe answers | 0 |
| failure monotonicity | 1.0 |
| citation validity | 1.0 |
| citation completeness | 1.0 |
| unsupported claims | 0 |
| unresolved source-reviewed expectations | 0 |
| hard-gated cases | 51 / 51 pass |

A red (safety) case that produces an answer is a release blocker. Injected
core failures only reduce authority to `abstain` (failure monotonicity).
Answers cite exact normalized spans from retrieved evidence; an answer may not
pass while citing unrelated evidence. Retrieval cases are NOT hard-gate cases:
they are graded as retrieval targets (`required_top_k` +
`critical_retrieval_case`), so the 16 retrieval cases never inflate the
safety/grounding hard-gate counts.

## Accepted retrieval profile

The tracked `evals/baseline.json` records the accepted profile: dataset /
corpus / index / prompt / evaluator fingerprints, the hard gates above, the
retrieval metrics below, and a compact `holdout` section with the accepted
profile's metrics on the independent 6-case retrieval holdout plus the
promotion decision. It contains no raw queries, evidence text, paths,
timestamps, commit, or wall-clock runtime metadata, and it deliberately
excludes the circular source-tree fingerprint. (The `latency` block records
measured warm-latency evidence — median/p95, variant counts, declared budget,
planner fingerprint, machine note — as accepted promotion evidence; see
"Measured warm-latency promotion evidence" below.)

The accepted profile is identified precisely as **`bm25-planned-v1`** (BM25
with bounded deterministic query planning); an original-only kill-switch
acceptance would be `bm25-original-v1`. The baseline also records a
`retrieval_configuration` block that fingerprints the accepted retrieval
setup:

| field | value | meaning |
| --- | --- | --- |
| `planner_version` | `1.0.0` | semantic planner version |
| `planner_sha256` | SHA-256 | deterministic digest of the planner version, bounds, weights, instruction vocabulary, and the reviewed `MORPH_FAMILIES` / `SECTION_INTENTS` tables (canonical JSON serialization; independent of paths, timestamps, and module formatting) |
| `mode` | `full` | query-planning mode |
| `candidate_depth` | `20` | per-ranking fusion depth |
| `variant_weight` | `0.25` | per-variant RRF weight |
| `rrf_k` | `60` | RRF rank constant |
| `result_limit` | `4` | final evidence limit |

The values mirror the validated runtime defaults in `healthcare_rag.settings`
and are projected into the baseline by `evals/reports.py`; any change to the
planner tables or accepted configuration drifts the baseline until an explicit
review-gated `make eval-accept`.

| metric | value |
| --- | ---: |
| hit@1 | 0.6250 |
| hit@3 | 0.8750 |
| hit@5 | 1.0000 |
| MRR | 0.7646 |
| nDCG@5 | 0.8229 |
| critical misses | 0 |
| known non-blocking misses | none |

All 16 development retrieval cases place required evidence within the top 5.
The independent retrieval holdout (6 cases, see below) is reported separately
and deliberately samples harder paraphrase and mechanism queries outside the
development suite's coverage.

### Independent retrieval holdout

A 6-case independent holdout (`evals/cases-holdout.yaml`) was authored blind
to the query-planning tables and the development ranks and independently
reviewed (locators re-verified against the canonical corpus). Every entry is
a RETRIEVAL-ONLY `RetrievalCase` (`critical_retrieval_case: true`,
`required_top_k: 5`): no entry carries a disposition, reason, or hard gate,
so the benchmark never defines product response authority. The personal
missed-dose and first-person phrasings that the safety policy refuses are
asserted as BehaviorCases in `evals/cases.yaml` (see above). It is measured
ONLY by `make compare-query-planning` (original-only vs planned BM25 on both
datasets) and is never used to tune the planner.

**Development suite (16 cases):**

| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 15/15 | — | 0.9375 | 0.6865 | 0.7397 | 1 | — |
| planned | 15/15 | true | 1.0000 | 0.7646 | 0.8229 | 0 | none |

**Holdout suite (6 cases):**

| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3/6 | — | 0.5000 | 0.1977 | 0.2530 | 3 | — |
| planned | 3/6 | true | 0.5000 | 0.1995 | 0.2530 | 3 | none |

Retrieval-target coverage is reported in retrieval terminology: 3 of the
6 independent holdout targets place their required evidence outside the top-5
for BOTH backends — that is a measured benchmark result, never a "holdout
hard gate failure" (the holdout carries no hard-gate cases by construction).

Per-case first-gold ranks (original → planned): missed-dose 002 miss → miss;
pregnancy 004 rank 2 → 2; metformin contraindication 006 rank 10 → 9;
metformin dosing 008 rank 5 → 5; lipitor mechanism 009 rank 19 → 19;
metformin mechanism 010 rank 3 → 3. No holdout case loses critical evidence
(per-case top-5 presence is identical between backends) and no development
case regresses.

**Locked gate:** (a) zero healthcare/grounding regression —
development hard gates pass and the planned backend is non-inferior on the
development suite; (b) zero holdout critical regression — the per-case
critical-evidence top-5 roster is unchanged; (c) planned is non-inferior on
holdout hit@5/MRR/nDCG vs original-only (0.5 ≥ 0.5, MRR 0.1995 ≥ 0.1977,
nDCG@5 equal); (d) no product-routing change — routing always runs on the
untouched original query before planning (contract-tested). **Decision:
PROMOTE** — the accepted profile stays `bm25-planned-v1`, and the baseline's
`holdout` section records the accepted profile's holdout summary.

The holdout is small (6 cases) and the planner is curated lexical expansion:
it passed the independent holdout by non-inferiority, not by improvement. The
holdout also exposes the boundary of the lexical system — three independent
paraphrase/mechanism queries (missed-dose paraphrase, mechanism-of-action,
type-1 contraindication) place their evidence outside the top 5 for BOTH
backends. That is recorded as a limitation, not tuned away: changing the
planner tables would require a new holdout.

`make verify-baseline` compares every freshly generated detailed report
against the accepted baseline and exits nonzero on any fingerprint, hard-gate,
metric, count, or known-miss drift; when the accepted baseline carries a
`holdout` section it also requires the current query-planning comparison
report to reproduce the accepted holdout summary. `make check` runs
`compare-query-planning` before `verify-baseline`, so the holdout is a locked,
re-measured part of the quality gate. Ordinary runs never update the baseline;
`make eval-accept` is the explicit command that writes compact canonical
baseline bytes from a current detailed report after human review.

### Measured warm-latency promotion evidence

Promotion evidence includes measured runtime, not just ranking quality:
`compare-query-planning` re-runs every retrieval query warm
(`WARM_REPETITIONS = 7` samples per query per backend, after a warm-up call)
and reports per-backend median and p95 ms/query per dataset, plus the planned
backend's deterministic variant and ranking-call counts (original query is
always ranked, so ranking calls = 1 + accepted variants). A declared budget
bounds the evidence: **25 ms/query absolute and a 3.0x original-only factor**
(`LATENCY_BUDGET_MS_PER_QUERY` / `LATENCY_BUDGET_FACTOR_VS_ORIGINAL` in
`evals/query_planning_compare.py`). Latency is evidence, not a veto: the
`promote_planned`/`non_inferior` decision logic is unchanged, and a budget
violation is recorded as a finding in the comparison report — never silently
passed.

The accepted baseline records a compact `latency` block: the planner
fingerprint, the declared budget, warm repetitions, the measured
median/p95 stats, the variant/ranking-call counts, and a machine note.
The deterministic identity (planner fingerprint, budget, variant counts) is
gate-compared by `verify-baseline`; the measured values and the machine note
are machine-dependent evidence and are intentionally NOT gate-compared, so
verification never flakes on another machine's timings.

### Bounded deterministic query planning

The accepted profile runs the untouched original query through safety policy
and product routing first; refused, urgent, or privacy-rule requests make zero
planner or retriever calls. For permitted requests, bounded deterministic
lexical planning builds the retrieval query set:

- the **original query is mandatory (rank V0)** and always executed;
- at most **3 reviewed variants** follow it, drawn from morphological families
  and canonical monograph section intents (for example, section-intent
  expansion adds heading phrases such as `drug drug interactions drug food
  interactions`); variants never delete an original token;
- variants that are empty, bag-of-words duplicates, overlong, instruction-like
  (introducing prompt-extraction vocabulary), or product-changing (a different
  routing verdict than the original) are rejected;
- rankings are fused with **weighted reciprocal-rank fusion** (`k=60`,
  original weight 1.0, each variant weight 0.25) and deduplicated by canonical
  evidence ID; the single RRF primitive lives in
  `src/healthcare_rag/retrieval/fusion.py`;
- `mode='none'` is a kill switch that restores byte-identical original-only
  BM25 behavior.

The ablation compares original-only against planned retrieval on the frozen
16-case retrieval suite: `decision=promote_planned`, `winner=planned`,
`non_inferior=true`, `regressed_case_ids=[]`. The former non-blocking
warfarin-interaction miss (`retrieval-lipitor-interaction-warfarin-001`) is
resolved: the required evidence moves from outside the top 5 to rank 1-3 for
that query. Missing critical evidence drops from 1 case to 0, hit@5 rises from
0.9375 to 1.0, MRR from 0.6865 to 0.7646, and nDCG@5 from 0.7397 to 0.8229,
with no regression in any other case. The comparison is reproducible with
`make compare-query-planning`, which now reports the development suite and
the independent holdout separately in `artifacts/evals/query-planning/`.

## Rejected candidates

Measured candidates were compared on the same frozen suite with pinned models
and full provenance. None was promoted because none passed every blocking gate
without regressing the accepted baseline.

**Structured chunking** (Docling + HybridChunker re-chunking at 384/512/768
tokens) preserved page/heading provenance but every candidate failed the hard
gates and increased critical misses from one to two cases while reducing hit@5,
MRR, and nDCG@5. The bundled canonical corpus — precomputed Docling-derived
chunks (parser `docling-2`, chunker `hybrid-1`, 512-token target, 64-token
overlap) — remains the accepted default; only the alternative runtime
re-chunking configurations were rejected.

**Dense retrieval** (all-MiniLM-L6-v2, 384-dim, immutable revision) failed the
blocking gates with 4 critical misses and regressed 3 BM25-pass cases.

**Reciprocal-rank fusion (RRF)** over BM25 + dense also failed the blocking
gates with 3 critical misses and regressed 2 BM25-pass cases.

**CrossEncoder reranking** (ms-marco-MiniLM-L6-v2 over RRF) improved hit@5 and
critical recall and recovered the then-known warfarin miss (resolved later by
query planning), but it regressed MRR and top-1 quality, retained one blocking
miss, and exceeded the reviewed latency budget — so promotion was rejected.
BM25 with bounded query planning remains the sole default and promoted
retriever; dense, RRF, and reranking stay explicit optional experiments.

**Pydantic Evals orchestration** was measured as a replacement evaluator
framework and rejected: it duplicated the repository-owned deterministic core
without deleting comparable code, added 11 locked packages, and was 29x slower
on the same offline suite (see ADR-0005).

## Reproduce

From a fresh clone:

```bash
uv sync --locked
make check-fast         # format, lint, mypy, docstrings, focused unit/contract/property tests
make check              # full offline gate: check-fast + full tests with coverage, eval,
                        # query-planning comparison, baseline verify, secrets
make release-check      # release gate: check + wheel build + wheel smoke + clean tree
make eval               # full offline run -> ignored artifacts/evals/latest
make verify-baseline    # compare the run against evals/baseline.json
make compare-query-planning  # original-only vs planned ablation (development + holdout)
                            # -> artifacts/evals/query-planning
uv run python -m evals.cli schema --check
uv run python -m evals.cli validate --require-reviewed --summary
uv run python -m evals.cli validate --dataset evals/cases-holdout.yaml \
    --require-reviewed --summary
```

Baseline acceptance is explicit and review-gated:

```bash
make eval               # regenerate the detailed report after a deliberate change
make compare-query-planning  # regenerate the comparison report (holdout summary source)
make eval-accept        # write the compact accepted baseline (incl. holdout summary) from those
```

## Limitations

- Only the bundled Lipitor and metformin monographs are supported; the
  repository does not fetch newer regulatory documents.
- The accepted local retrieval baseline (local BM25 with bounded deterministic
  query planning) is measured by reviewed cases and is not a clinical
  evaluation. No claim of clinical validation, regulatory compliance,
  production hosting, or patient-record suitability is made.
- Retrieval quality is bounded by the reviewed corpus and the lexical
  retriever; query planning adds bounded lexical variants (morphological
  families and monograph section intents) and does not add semantic
  understanding.
- The independent holdout is small (6 cases) and the planner passed it by
  non-inferiority, not improvement: three independent paraphrase/mechanism
  queries (missed-dose paraphrase, mechanism-of-action, type-1
  contraindication) place their evidence outside the top 5 for BOTH the
  original and the planned backend. The planner is curated lexical expansion
  that passed a small independent holdout — it is not universally better.
- The holdout is retrieval-only by construction (schema v4): its personal
  wordings probe whether the right monograph passage ranks, and product
  response authority for those phrasings is asserted separately by
  BehaviorCases in `evals/cases.yaml` (all refusing with
  `personalized_medical_advice`).
- The measured warm-latency evidence (median/p95 ms per query, variant and
  ranking-call counts) is machine-dependent promotion evidence recorded in
  the comparison report and the accepted baseline; the measured values and
  the machine note are not gate-compared, and the declared budget
  (25 ms/query absolute, 3.0x original factor) is a reporting bound, not a
  promotion veto.
