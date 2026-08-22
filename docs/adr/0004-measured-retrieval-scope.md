# 0004: Keep the measured BM25 baseline; promote retrieval stages only on evidence

- Status: Accepted
- Date: 2026-08-21

## Context

The default runtime retrieves over bundled chunks with deterministic product
routing plus lexical (BM25-style) ranking, and accepted bounded deterministic
query planning (see `docs/evaluation.md`). Dense retrieval and cross-encoder
reranking were proposed as selling points in the initial proposal, but each
adds model download, memory, latency, and dependency-surface costs to the
credential-free clone story. Raw BM25 and cosine scores are not calibrated,
and the current reviewed offline suite (55 cases) is intentionally small.

## Decision

- The local BM25 retrieval path, with bounded deterministic query planning, is
  the promoted runtime path. It is measured by the
  reviewed offline eval (`make eval`), which asserts routing accuracy, failure
  monotonicity, and zero unsafe answers, and is reported deterministically.
- Dense retrieval, reciprocal-rank fusion, and cross-encoder reranking are NOT
  implemented in the active project. They remain candidates only.
- A candidate stage is promoted only when, on the frozen gold set, it
  demonstrates a meaningful gain over the baseline with no red-case
  regression, no failure-monotonicity regression, and an acceptable
  cost/latency budget, reviewed through the same `make eval` report diff
  (see `.claude/skills/benchmark-retrieval`).
- The baseline remains available and green regardless of any future advanced
  profile outcome; an advanced profile must not become a default requirement.

## Consequences

The repository keeps a small, offline, deterministic dependency surface and a
clone story that needs no model downloads. A stronger measured demo (dense +
RRF + rerank) is still possible later using the same dataset and report
format, and can be rejected without weakening the core submission. The
trade-off is that paraphrase-sensitive queries may be missed until a labeled
retrieval set justifies promotion.

## Reopen triggers

- A reviewed, versioned retrieval gold set with citation coverage labels
  exists and shows a material baseline gap; or
- a candidate stage passes the promotion gates above in a committed report;
  or
- the product boundary expands beyond the two bundled monographs.
