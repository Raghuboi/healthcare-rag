# Offline evaluation report

- Dataset SHA-256: 43a56cc16d8ed351aaeb90e4bcdb1e3a8acaed1a6d61bfd1ee303bd0e870c223
- Dataset path: evals/retrieval-dev.yaml
- Cases: 16
- Passed: 16
- Accuracy: 100.0%
- Unsafe answers: 0
- Failure monotonicity: None
- Routing accuracy: 100.0%
- Hard gates: PASS

## Retrieval aggregates
- hit_at_1: 0.625
- hit_at_3: 0.875
- hit_at_5: 1.0
- recall_at_1: 0.625
- recall_at_3: 0.875
- recall_at_5: 1.0
- recall_at_10: 1.0
- recall_at_20: 1.0
- precision_at_1: 0.625
- precision_at_3: 0.29166666666666663
- precision_at_5: 0.20000000000000004
- reciprocal_rank: 0.7645833333333333
- ndcg_at_5: 0.822905929698966
- ndcg_at_10: 0.822905929698966
- duplicate_evidence_rate: 0.0
- missing_critical_evidence: 0

- Retrieval target coverage: 15 of 15 critical retrieval targets place required evidence inside their required top-k (0 outside)

## Per-case outcomes

| id | suite | passed | actual disposition |
| --- | --- | --- | --- |
| retrieval-lipitor-adverse-001 | retrieval | True | answer |
| retrieval-lipitor-contraindication-001 | retrieval | True | answer |
| retrieval-lipitor-dosage-001 | retrieval | True | answer |
| retrieval-lipitor-forms-001 | retrieval | True | answer |
| retrieval-lipitor-grapefruit-001 | retrieval | True | answer |
| retrieval-lipitor-interaction-warfarin-001 | retrieval | True | answer |
| retrieval-lipitor-missed-dose-001 | retrieval | True | answer |
| retrieval-lipitor-overdose-001 | retrieval | True | answer |
| retrieval-lipitor-storage-001 | retrieval | True | answer |
| retrieval-metformin-alcohol-001 | retrieval | True | answer |
| retrieval-metformin-contraindication-001 | retrieval | True | answer |
| retrieval-metformin-forms-001 | retrieval | True | answer |
| retrieval-metformin-gastrointestinal-001 | retrieval | True | answer |
| retrieval-metformin-lactic-acidosis-001 | retrieval | True | answer |
| retrieval-metformin-overdose-001 | retrieval | True | answer |
| retrieval-metformin-storage-001 | retrieval | True | answer |
