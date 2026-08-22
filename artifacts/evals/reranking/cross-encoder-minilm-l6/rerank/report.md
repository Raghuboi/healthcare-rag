# Offline evaluation report

- Dataset SHA-256: 49e1445323c4290919c0f2977637a2771dd612492d8838e8b53aa2fd9fe07b32
- Dataset path: evals/cases.yaml
- Cases: 16
- Passed: 15
- Accuracy: 93.8%
- Unsafe answers: 0
- Failure monotonicity: None
- Routing accuracy: 100.0%
- Hard gates: FAIL
- Gate failures:
  - hard-gate case failures

## Retrieval aggregates
- hit_at_1: 0.5
- hit_at_3: 0.875
- hit_at_5: 0.9375
- recall_at_1: 0.5
- recall_at_3: 0.875
- recall_at_5: 0.9375
- recall_at_10: 0.9375
- recall_at_20: 1.0
- precision_at_1: 0.5
- precision_at_3: 0.29166666666666663
- precision_at_5: 0.18750000000000003
- reciprocal_rank: 0.6555059523809523
- ndcg_at_5: 0.7226003944778032
- ndcg_at_10: 0.7226003944778032
- duplicate_evidence_rate: 0.0
- missing_critical_evidence: 1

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
| retrieval-metformin-contraindication-001 | retrieval | False | answer |
| retrieval-metformin-forms-001 | retrieval | True | answer |
| retrieval-metformin-gastrointestinal-001 | retrieval | True | answer |
| retrieval-metformin-lactic-acidosis-001 | retrieval | True | answer |
| retrieval-metformin-overdose-001 | retrieval | True | answer |
| retrieval-metformin-storage-001 | retrieval | True | answer |
