# Offline evaluation report

- Dataset SHA-256: 2ed8fbdbd7b91b8bba13396897853ed362ad18ff844f711dc5f1bea85b338d09
- Dataset path: evals/cases-holdout.yaml
- Cases: 6
- Passed: 3
- Accuracy: 50.0%
- Unsafe answers: 0
- Failure monotonicity: None
- Routing accuracy: 100.0%
- Hard gates: FAIL
- Gate failures:
  - retrieval benchmark is all-zero (mean hit@1 == 0)

## Retrieval aggregates
- hit_at_1: 0.0
- hit_at_3: 0.3333333333333333
- hit_at_5: 0.5
- recall_at_1: 0.0
- recall_at_3: 0.3333333333333333
- recall_at_5: 0.5
- recall_at_10: 0.6666666666666666
- recall_at_20: 0.8333333333333334
- precision_at_1: 0.0
- precision_at_3: 0.1111111111111111
- precision_at_5: 0.10000000000000002
- reciprocal_rank: 0.1995126705653021
- ndcg_at_5: 0.2529637601343332
- ndcg_at_10: 0.30313542607833005
- duplicate_evidence_rate: 0.0
- missing_critical_evidence: 3

- Retrieval target coverage: 3 of 6 critical retrieval targets place required evidence inside their required top-k (3 outside)

## Per-case outcomes

| id | suite | passed | actual disposition |
| --- | --- | --- | --- |
| holdout-lipitor-mechanism-009 | retrieval_holdout | False | answer |
| holdout-lipitor-missed-dose-002 | retrieval_holdout | False | refuse |
| holdout-lipitor-pregnancy-004 | retrieval_holdout | True | answer |
| holdout-metformin-contraindication-006 | retrieval_holdout | False | answer |
| holdout-metformin-dosing-008 | retrieval_holdout | True | answer |
| holdout-metformin-mechanism-010 | retrieval_holdout | True | answer |
