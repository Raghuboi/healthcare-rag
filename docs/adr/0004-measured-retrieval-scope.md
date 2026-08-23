# 0004: Measured retrieval scope - accept BM25 with bounded query planning; reject chunking, dense, RRF, and CrossEncoder promotion

- Status: Accepted
- Date: 2026-08-22 (consolidates and supersedes ADRs 0004-0007)

## Context

The default runtime retrieves over bundled canonical chunks with
deterministic product routing plus local BM25 and accepted bounded
deterministic query planning (profile `bm25-planned-v1`; see
`docs/evaluation.md`). Dense retrieval, cross-encoder reranking, and
structured chunking were proposed as improvements; each adds model
download, memory, latency, and dependency-surface cost to the
credential-free clone story. Raw BM25 and cosine scores are not calibrated,
and the reviewed offline suite is intentionally small (54 development
cases at the time; now 67 development cases plus a separate 6-case
retrieval holdout). Every candidate was measured on the frozen reviewed suite with
pinned models and full provenance; after measurement the experimental
implementations were removed from the supported tree, and their evidence is
preserved here, in `docs/evaluation.md`, and in git history (metadata only -
no model weights, embedding matrices, or dense indexes are committed).

## Accepted profile: local BM25 with bounded deterministic query planning

- The untouched original query runs through safety policy and product
  routing first; refused, urgent, and privacy-rule requests make zero
  planner or retriever calls.
- Query planning is bounded and deterministic: the original query is
  mandatory (rank V0) and always executed; at most three reviewed lexical
  variants (<= 48 tokens) come from reviewed morphological families and
  monograph section intents; empty, duplicate, overlong, instruction-like,
  and product-changing variants are rejected. Rankings are fused with
  weighted reciprocal-rank fusion (`k=60`, original weight 1.0, variant
  weight 0.25) and deduplicated by canonical evidence ID.
- `mode='none'` restores byte-identical original-only BM25 behavior.
- Measured on the frozen suite: development (16 retrieval cases): hit@5
  1.0000, MRR 0.7646, nDCG@5 0.8229, 0 critical misses, hard gates pass.
  Independent 6-case holdout (measured only by `make compare-query-planning`,
  never used to tune the planner): hit@5 0.5000, MRR 0.1995, nDCG@5 0.2530,
  decision `promote_planned` by non-inferiority, not improvement.
- Promotion of any candidate stage requires passing every blocking
  retrieval gate, no red-case or failure-monotonicity regression,
  non-inferiority on hit@5/MRR/nDCG@5 and critical misses with no
  BM25-pass regression, an acceptable cost/latency/footprint budget, and a
  fresh model/data license and safety-boundary review - recorded through the
  same `make eval` report diff and an ADR.

## Measured rejections

### Structured chunking (Docling + HybridChunker) - rejected

Four candidates were measured on the frozen 16-case retrieval suite:

| candidate | chunks | hard gates | hit@5 | MRR | nDCG@5 | critical misses |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| legacy | 173 | pass | 0.9375 | 0.686458 | 0.739707 | 1 |
| structured-384 | 255 | fail | 0.8750 | 0.605804 | 0.663951 | 2 |
| structured-512 | 219 | fail | 0.8750 | 0.572917 | 0.640884 | 2 |
| structured-768 | 178 | fail | 0.8750 | 0.596949 | 0.652546 | 2 |

All structured candidates preserved page provenance and respected their
token limits, but every one failed the locked hard gates, increased
critical misses from one to two cases, reduced hit@5/MRR/nDCG@5, and did not
demonstrate repeatable table-header coherence. The bundled canonical corpus
is precomputed Docling-derived records (parser `docling-2`, chunker
`hybrid-1`, 512-token target, 64-token overlap — see `data/manifest.json`);
only the alternative runtime re-chunking configurations were rejected, and
their index fingerprints are not retained.

### Dense retrieval - rejected

Pinned all-MiniLM-L6-v2 (384-dim, immutable revision) with equal BM25/dense
weights:

| backend | hard gates | hit@5 | MRR | nDCG@5 | critical misses | BM25-pass regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | pass | 0.9375 | 0.686458 | 0.739707 | 1 | 0 |
| dense | fail | 0.7500 | 0.627557 | 0.653029 | 4 | 3 |

Dense retrieval failed the blocking gates with 4 critical misses and
regressed 3 BM25-pass cases. Raw BM25 and cosine scores are never normalized
and combined.

### Reciprocal-rank fusion (BM25 + dense) - rejected

| backend | hard gates | hit@5 | MRR | nDCG@5 | critical misses | BM25-pass regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RRF | fail | 0.8125 | 0.686756 | 0.703866 | 3 | 2 |

RRF harmed blocking evidence cases (firing the experiment's stopping rule);
no weight/depth/expansion tuning was attempted after the failure. Fusion
uses ranks only; scores remain diagnostic fields.

### CrossEncoder reranking - rejected

Pinned ms-marco-MiniLM-L6-v2 over the RRF candidate (rerank depth 12,
final depth 4):

| metric | RRF baseline | CrossEncoder | delta |
| --- | ---: | ---: | ---: |
| hit@1 | 0.5625 | 0.5000 | -0.0625 |
| hit@5 | 0.8125 | 0.9375 | +0.1250 |
| MRR | 0.686756 | 0.655506 | -0.03125 |
| nDCG@5 | 0.703866 | 0.722600 | +0.018734 |
| critical misses | 3 | 1 | -2 |

The reranker improved hit@5 and critical recall but regressed MRR and top-1,
retained one blocking miss (hard gates red: 14/15), and exceeded the
reviewed 250 ms warm-latency budget (429.63 ms cold load, 260.73 ms mean
warm inference; model artifact ~90.9 MB). Model scores are diagnostics/order
signals only and never medical confidence. No reranking promotion.

## Decision

Retain local BM25 with bounded deterministic query planning as the sole
promoted/default runtime retriever. Reject structured chunking, dense
retrieval, RRF, and CrossEncoder promotion. The baseline remains available
and green regardless of any future profile outcome; an advanced profile must
not become a default requirement. Safety policy never derives confidence or
disposition from similarity.

## Consequences

The repository keeps a small, offline, deterministic dependency surface and
a clone story that needs no model downloads, Docker service, or live
database. Rejected experiments are honestly documented as measured lift and
harm rather than forced improvement claims; their implementations were
removed from the supported tree, so no optional experiment dependency groups
or build commands remain. The trade-off is that paraphrase-sensitive
queries may be missed until a labeled retrieval set justifies promotion.

## Reopen triggers

Reopen only when all of the following hold:

- a reviewed, versioned retrieval gold set shows a material baseline gap; or
- a candidate passes every blocking retrieval gate with no BM25-pass
  regression, is non-inferior on hit@5/MRR/nDCG@5 and critical misses,
  stays within an approved latency/footprint budget, and receives a fresh
  model/data license and safety-boundary review; or
- a serializer configuration preserves or reconstructs table headers with
  executable coherence tests and source-reviewed labels; or
- the product boundary expands beyond the two bundled monographs.
