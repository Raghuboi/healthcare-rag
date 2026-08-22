# 0006: Keep BM25 default after dense and RRF retrieval comparison

- Status: Accepted
- Date: 2026-08-22

## Context

The frozen 55-case evaluation suite exposes 16 source-reviewed retrieval cases.
A comparison experiment implemented independent local BM25, pinned dense, and
reciprocal-rank fusion (RRF) backends so semantic retrieval could be measured
rather than assumed. The dense experiment used
`sentence-transformers/all-MiniLM-L6-v2` at immutable revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, normalized 384-dimensional
embeddings, Sentence Transformers 6.0.0, equal BM25/dense weights, RRF `k=60`,
and candidate depth 20.

The index bound model/config/library, canonical corpus and accepted-index
fingerprints, sorted evidence IDs, matrix checksum, normalization, dimension,
and document count. It contained 173 records and occupied 271,860 bytes during
the experiment. The matrix was removed after measurement; only metadata and
content-safe reports are committed.

| backend | hard gates | hit@5 | MRR | nDCG@5 | critical misses | BM25-pass regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | pass | 0.9375 | 0.686458 | 0.739707 | 1 | 0 |
| dense | fail | 0.7500 | 0.627557 | 0.653029 | 4 | 3 |
| RRF | fail | 0.8125 | 0.686756 | 0.703866 | 3 | 2 |

The final measured mean retrieval-case times on the execution host were
approximately 2.50 ms for BM25, 8.53 ms for dense, and 9.42 ms for RRF. RRF stayed below
the reviewed 250 ms experimental budget, but latency cannot override evidence
regressions.

## Decision

Retain local BM25 with bounded deterministic query planning as the sole
promoted/default runtime retriever. Keep dense and RRF
as explicit optional experiment surfaces only.

- RRF harmed blocking evidence cases, firing the experiment's stopping rule.
  No weight, depth, query-expansion, or score-normalization tuning was
  attempted after observing the failure.
- Raw BM25 and cosine scores are never normalized and combined. Fusion uses
  ranks only; raw and normalized scores remain diagnostic fields.
- Default sync, import, tests, and wheel metadata exclude Sentence Transformers,
  NumPy, model weights, and the embedding matrix.
- `healthcare-rag doctor` is read-only and reports unprepared state honestly.
  `build-index` is the only explicit model/index preparation command.
- Safety policy never derives confidence or disposition from similarity.

## Consequences

The default clone remains model-free and deterministic. The optional adapter,
strict index loader, pure RRF function, and comparison command remain available
for reproducible future experiments. A clean clone must explicitly install the
`retrieval-dense` group and build the index before dense/RRF can run.

## Reopen triggers

Reopen only when a new pinned model/config:

- passes every blocking retrieval gate with no BM25-pass regression;
- is non-inferior on hit@5, MRR, nDCG@5, duplicate evidence, and critical misses;
- remains within an approved local artifact/latency budget; and
- receives a fresh model/data license and safety-boundary review.
