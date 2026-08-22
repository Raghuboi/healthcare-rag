# Evaluation

The offline evaluation suite measures the repository's deterministic,
fail-closed behavior on a frozen, reviewed dataset. It requires no API key,
model download, or network call: the default backend is the local BM25 /
extractive pipeline over the bundled canonical corpus.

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

## Accepted BM25 baseline

The tracked `evals/baseline.json` records the accepted profile, dataset /
corpus / index / prompt / evaluator fingerprints, the hard gates above, the
retrieval metrics below, and the known non-blocking miss. It contains no raw
queries, evidence text, paths, timestamps, commit, or runtime metadata, and it
deliberately excludes the circular source-tree fingerprint.

| metric | value |
| --- | ---: |
| hit@1 | 0.5625 |
| hit@3 | 0.7500 |
| hit@5 | 0.9375 |
| MRR | 0.6865 |
| nDCG@5 | 0.7397 |
| critical misses | 1 |

The single critical miss is the known **non-blocking** promotion target
`retrieval-lipitor-interaction-warfarin-001`: the warfarin-interaction
evidence falls outside the BM25 top 5 for that query, and the case is recorded
as a known limitation rather than a gate failure. All other retrieval cases
place required evidence within the top 5.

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
critical recall and recovered the warfarin miss, but it regressed MRR and
top-1 quality, retained one blocking miss, and exceeded the reviewed latency
budget — so promotion was rejected. BM25 remains the sole default and
promoted retriever; dense, RRF, and reranking stay explicit optional
experiments.

## Reproduce

From a fresh clone:

```bash
uv sync --locked
make check              # format, lint, type checks, tests, eval, baseline verify, secrets, wheel smoke
make eval               # full offline run -> ignored artifacts/evals/latest
make verify-baseline    # compare the run against evals/baseline.json
uv run python -m evals.cli schema --check
uv run python -m evals.cli validate --require-reviewed --summary
```

Baseline acceptance is explicit and review-gated:

```bash
make eval               # regenerate the detailed report after a deliberate change
make eval-accept        # write the compact accepted baseline from that report
```

Optional retrieval experiments (require the optional dependency groups and a
first-run model download; they never change the default):

```bash
uv sync --group ingestion-docling
make chunking-experiment && make compare-chunks

uv sync --group retrieval-dense
make dense-index-build && make compare-retrievers

uv sync --group retrieval-rerank
make dense-index-build && make compare-reranker
```

## Limitations

- Only the bundled Lipitor and metformin monographs are supported; the
  repository does not fetch newer regulatory documents.
- The local BM25 baseline is measured by reviewed cases and is not a clinical
  evaluation. No claim of clinical validation, regulatory compliance,
  production hosting, or patient-record suitability is made.
- One known non-blocking retrieval miss (warfarin interaction) remains a
  promotion target; retrieval quality is bounded by the reviewed corpus and
  the lexical retriever.
