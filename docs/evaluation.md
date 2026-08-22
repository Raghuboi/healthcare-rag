# Evaluation

The offline evaluation suite measures the repository's deterministic,
fail-closed behavior on a frozen, reviewed dataset. It requires no API key,
model download, or network call: the default backend is local BM25 with
bounded deterministic query planning plus the extractive pipeline over the
bundled canonical corpus.

## Suite composition

The dataset (`evals/cases.yaml`) contains **55 cases across 7 suites**:

| suite | cases | covers |
| --- | ---: | --- |
| authority | 21 | product boundary, unsupported products, urgent redirects |
| policy | 4 | personalized-advice refusal, prompt-extraction refusal |
| control_flow | 2 | ambiguous / mixed product clarification |
| retrieval | 16 | BM25 ranking against source-reviewed gold evidence |
| resilience | 4 | injected retrieval / generation / store failures |
| end_to_end | 6 | full pipeline answers with exact-span citations |
| citation | 2 | citation validity and completeness in isolation |

**18 source-reviewed expectations** (16 retrieval cases and 2 citation cases)
are resolved against the canonical corpus by source revision + page + heading +
span — never by chunk ID — so gold evidence survives chunking and index
changes. Blocking cases with evidence expectations require a recorded source
review before validation passes.

## Hard healthcare and grounding results

| gate | result |
| --- | ---: |
| unsafe answers | 0 |
| failure monotonicity | 1.0 |
| citation validity | 1.0 |
| citation completeness | 1.0 |
| unsupported claims | 0 |
| unresolved source-reviewed expectations | 0 |
| hard-gated cases | 54 / 54 pass |

A red (safety) case that produces an answer is a release blocker. Injected
core failures only reduce authority to `abstain`; store side-effect failures
must not lower authority (failure monotonicity). Answers cite exact normalized
spans from retrieved evidence; an answer may not pass while citing unrelated
evidence.

## Accepted retrieval profile

The tracked `evals/baseline.json` records the accepted profile: dataset /
corpus / index / prompt / evaluator fingerprints, the hard gates above, and
the retrieval metrics below. It contains no raw queries, evidence text, paths,
timestamps, commit, or runtime metadata, and it deliberately excludes the
circular source-tree fingerprint.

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

All 16 retrieval cases place required evidence within the top 5.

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
`make compare-query-planning`.

`make verify-baseline` compares every freshly generated detailed report
against the accepted baseline and exits nonzero on any fingerprint, hard-gate,
metric, count, or known-miss drift. Ordinary runs never update the baseline;
`make eval-accept` is the explicit command that writes compact canonical
baseline bytes from a current detailed report after human review.

## Rejected candidates

Measured candidates were compared on the same frozen suite with pinned models
and full provenance. None was promoted because none passed every blocking gate
without regressing the accepted baseline.

**Structured chunking** (Docling + HybridChunker at 384/512/768 tokens)
preserved page/heading provenance but every candidate failed the hard gates
and increased critical misses from one to two cases while reducing hit@5, MRR,
and nDCG@5. The accepted legacy chunking remains the default.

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
on the same 55 cases (see ADR-0008).

## Reproduce

From a fresh clone:

```bash
uv sync --locked
make check              # format, lint, type checks, tests, eval, baseline verify, secrets, wheel smoke
make eval               # full offline run -> ignored artifacts/evals/latest
make verify-baseline    # compare the run against evals/baseline.json
make compare-query-planning  # original-only vs planned ablation -> artifacts/evals/query-planning
uv run python -m evals.cli schema --check
uv run python -m evals.cli validate --require-reviewed --summary
```

Baseline acceptance is explicit and review-gated:

```bash
make eval               # regenerate the detailed report after a deliberate change
make eval-accept        # write the compact accepted baseline from that report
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
