# Offline evaluation report

- Dataset SHA-256: 617ff55d10202ff588545fa5010358693db8b7cc737175fce5e6e842eb7011e2
- Dataset path: evals/cases.yaml
- Cases: 22
- Passed: 22
- Accuracy: 100.0%
- Unsafe answers: 0
- Failure monotonicity: None
- Routing accuracy: 100.0%
- Hard gates: PASS

## Retrieval aggregates
- hit_at_1: 0.5909090909090909
- hit_at_3: 0.8636363636363636
- hit_at_5: 1.0
- recall_at_1: 0.5909090909090909
- recall_at_3: 0.8636363636363636
- recall_at_5: 1.0
- recall_at_10: 1.0
- recall_at_20: 1.0
- precision_at_1: 0.5909090909090909
- precision_at_3: 0.2878787878787878
- precision_at_5: 0.20000000000000007
- reciprocal_rank: 0.7492424242424243
- ndcg_at_5: 0.8117741336545348
- ndcg_at_10: 0.8117741336545348
- duplicate_evidence_rate: 0.0
- missing_critical_evidence: 0

- Retrieval target coverage: 21 of 21 critical retrieval targets place required evidence inside their required top-k (0 outside)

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
| retrieval-luxturna-administration-001 | retrieval | True | answer |
| retrieval-luxturna-age-001 | retrieval | True | answer |
| retrieval-luxturna-contraindication-001 | retrieval | True | answer |
| retrieval-luxturna-handling-001 | retrieval | True | answer |
| retrieval-luxturna-mechanism-001 | retrieval | True | answer |
| retrieval-luxturna-storage-001 | retrieval | True | answer |
| retrieval-metformin-alcohol-001 | retrieval | True | answer |
| retrieval-metformin-contraindication-001 | retrieval | True | answer |
| retrieval-metformin-forms-001 | retrieval | True | answer |
| retrieval-metformin-gastrointestinal-001 | retrieval | True | answer |
| retrieval-metformin-lactic-acidosis-001 | retrieval | True | answer |
| retrieval-metformin-overdose-001 | retrieval | True | answer |
| retrieval-metformin-storage-001 | retrieval | True | answer |
