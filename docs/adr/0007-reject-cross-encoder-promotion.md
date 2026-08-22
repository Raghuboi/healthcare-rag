# 0007: Reject CrossEncoder promotion after bounded incremental evaluation

- Status: Accepted
- Date: 2026-08-22

## Context

A bounded incremental experiment evaluated a second-stage reranker over the
optional RRF candidate from ADR-0006. The experiment pinned
`cross-encoder/ms-marco-MiniLM-L6-v2` to revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`, used Sentence Transformers
6.0.0, max length 512, batch size 16, candidate depth 20, rerank depth 12,
and runtime final depth 4.

| metric | RRF baseline | CrossEncoder | delta |
| --- | ---: | ---: | ---: |
| hit@1 | 0.5625 | 0.5000 | -0.0625 |
| hit@5 | 0.8125 | 0.9375 | +0.1250 |
| MRR | 0.686756 | 0.655506 | -0.03125 |
| nDCG@5 | 0.703866 | 0.722600 | +0.018734 |
| critical misses | 3 | 1 | -2 |

The reranker improved three case ranks, harmed three, preserved eight of nine
RRF top-1 successes, and introduced no new RRF-pass hard-case failure. It
recovered the warfarin and Lipitor contraindication cases, but the metformin
contraindication case remained a blocking top-5 failure. Candidate hard gates
therefore remained red (14/15 hard cases), while MRR and top-1 quality
regressed.

Measured final runtime evidence was 429.63 ms cold load and 260.73 ms mean warm
inference per retrieval case, exceeding the reviewed 250 ms budget. The pinned
model artifact was 90,870,598 bytes and its loaded model footprint was
90,862,596 bytes.

## Decision

Reject CrossEncoder promotion. Keep the bounded implementation as an explicit
optional experiment only; BM25 remains the sole default/promoted retriever.

- Model scores are diagnostics/order signals only and never medical confidence.
- The adapter validates that no candidate ID is invented, lost, duplicated, or
  silently truncated.
- The optional fallback path is permitted only by explicit config and records
  `reranker_fallback`; a required reranker propagates a typed retrieval outage.
- Refuse, urgent redirect, and clarification policy terminals never call the
  retrieval/reranking pipeline.
- Default sync, import, check, and wheel exclude the model and optional group.

## Consequences

The repository honestly demonstrates incremental lift and harm rather than
forcing an improvement claim. The candidate materially improves hit@5 and
critical recall but does not justify its MRR/top-1 loss, remaining hard failure,
or latency/model footprint. Committed artifacts are metadata-only; model
weights and dense matrices are not shipped.

## Reopen triggers

Reopen only for a pinned, license-reviewed reranker/config that:

- passes every blocking case and preserves all baseline top-1 successes;
- improves or preserves both MRR and nDCG@5;
- stays below the approved warm-latency and footprint budgets; and
- preserves candidate identity under the same executable contract tests.
