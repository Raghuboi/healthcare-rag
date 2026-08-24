# Query-planning comparison

- Decision: promote_planned
- Winner: planned

## development (22 cases)

- Criteria: duplicate_evidence_rate <= original; hard_gates pass; hit_at_5 >= original; missing_critical_evidence <= original; ndcg_at_5 >= original; reciprocal_rank >= original; regressed_case_ids empty
- Critical regressions: []
- Non-regression: zero critical retrieval regressions
- Retrieval target coverage (critical cases inside required top-k): original 21/21, planned 21/21

| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 21/21 | True | 0.9545454545454546 | 0.7151515151515152 | 0.7680417380799447 | 1.0 | 0 |
| planned | 21/21 | True | 1.0 | 0.7492424242424243 | 0.8117741336545348 | 0.0 | 0 |
Per-case first-gold rank (1-based; 'miss' when absent):

| case | original | planned |
| --- | --- | --- |
| retrieval-lipitor-adverse-001 | 5 | 5 |
| retrieval-lipitor-contraindication-001 | 1 | 1 |
| retrieval-lipitor-dosage-001 | 1 | 1 |
| retrieval-lipitor-forms-001 | 1 | 1 |
| retrieval-lipitor-grapefruit-001 | 3 | 3 |
| retrieval-lipitor-interaction-warfarin-001 | 6 | 2 |
| retrieval-lipitor-missed-dose-001 | 4 | 1 |
| retrieval-lipitor-overdose-001 | 3 | 2 |
| retrieval-lipitor-storage-001 | 1 | 1 |
| retrieval-luxturna-administration-001 | 1 | 1 |
| retrieval-luxturna-age-001 | 2 | 2 |
| retrieval-luxturna-contraindication-001 | 4 | 4 |
| retrieval-luxturna-handling-001 | 1 | 1 |
| retrieval-luxturna-mechanism-001 | 1 | 1 |
| retrieval-luxturna-storage-001 | 1 | 2 |
| retrieval-metformin-alcohol-001 | 1 | 1 |
| retrieval-metformin-contraindication-001 | 5 | 5 |
| retrieval-metformin-forms-001 | 1 | 1 |
| retrieval-metformin-gastrointestinal-001 | 1 | 1 |
| retrieval-metformin-lactic-acidosis-001 | 2 | 2 |
| retrieval-metformin-overdose-001 | 1 | 1 |
| retrieval-metformin-storage-001 | 1 | 1 |

## holdout (6 cases)

- Criteria: critical_regressed_case_ids empty; duplicate_evidence_rate <= original; hit_at_5 >= original; missing_critical_evidence <= original; ndcg_at_5 >= original; reciprocal_rank >= original; regressed_case_ids empty
- Critical regressions: []
- Non-regression: zero critical retrieval regressions
- Retrieval target coverage (critical cases inside required top-k): original 3/6, planned 3/6

| backend | targets in top-5 | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 3/6 | True | 0.5 | 0.1976608187134503 | 0.2529637601343332 | 3.0 | 0 |
| planned | 3/6 | True | 0.5 | 0.1995126705653021 | 0.2529637601343332 | 3.0 | 0 |
Per-case first-gold rank (1-based; 'miss' when absent):

| case | original | planned |
| --- | --- | --- |
| holdout-lipitor-mechanism-009 | 19 | 19 |
| holdout-lipitor-missed-dose-002 | miss | miss |
| holdout-lipitor-pregnancy-004 | 2 | 2 |
| holdout-metformin-contraindication-006 | 10 | 9 |
| holdout-metformin-dosing-008 | 5 | 5 |
| holdout-metformin-mechanism-010 | 3 | 3 |

## Warm latency evidence (measured)

- Declared budget: 25.0 ms/query absolute, 3.0x original factor
- Planner fingerprint: 4da512264db76531f3abd09636f6d72b8ac0d3f1d8bce8aed8fac8ce10816f4b
- Warm repetitions per query: 7
- Machine: linux-x86_64; CPython 3.12.12

### development (per query)
- original: median 0.9931375006999588 ms, p95 1.5412909997394308 ms
- planned: median 1.6142844997375505 ms, p95 4.943869000271661 ms; variants/query median 2.5, p95 3.0; ranking calls/query median 3.5, p95 4.0
- Budget exceeded: False

### holdout (per query)
- original: median 0.37128900112293195 ms, p95 0.9809000002860557 ms
- planned: median 0.8084519995463779 ms, p95 4.124646999116521 ms; variants/query median 1.0, p95 3.0; ranking calls/query median 2.0, p95 4.0
- Budget exceeded: False

Findings:
- development: planned warm median 1.6 ms/query within budget (25.0 ms absolute; 1.63x vs original 1.0 ms)
- holdout: planned warm median 0.8 ms/query within budget (25.0 ms absolute; 2.18x vs original 0.4 ms)

