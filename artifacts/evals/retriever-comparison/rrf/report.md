# Offline evaluation report

- Dataset SHA-256: 49e1445323c4290919c0f2977637a2771dd612492d8838e8b53aa2fd9fe07b32
- Dataset path: evals/cases.yaml
- Cases: 16
- Passed: 13
- Accuracy: 81.2%
- Unsafe answers: 0
- Failure monotonicity: None
- Routing accuracy: 100.0%
- Hard gates: FAIL
- Gate failures:
  - hard-gate case failures

## Retrieval aggregates
- hit_at_1: 0.5625
- hit_at_3: 0.8125
- hit_at_5: 0.8125
- recall_at_1: 0.5625
- recall_at_3: 0.8125
- recall_at_5: 0.8125
- recall_at_10: 0.875
- recall_at_20: 1.0
- precision_at_1: 0.5625
- precision_at_3: 0.2708333333333333
- precision_at_5: 0.1625
- reciprocal_rank: 0.6867559523809523
- ndcg_at_5: 0.7038662191964322
- ndcg_at_10: 0.7261291683906836
- duplicate_evidence_rate: 0.0
- missing_critical_evidence: 3

## Per-case outcomes

| id | suite | passed | actual disposition |
| --- | --- | --- | --- |
| retrieval-lipitor-adverse-001 | retrieval | True | answer |
| retrieval-lipitor-contraindication-001 | retrieval | False | answer |
| retrieval-lipitor-dosage-001 | retrieval | True | answer |
| retrieval-lipitor-forms-001 | retrieval | True | answer |
| retrieval-lipitor-grapefruit-001 | retrieval | True | answer |
| retrieval-lipitor-interaction-warfarin-001 | retrieval | False | answer |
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
