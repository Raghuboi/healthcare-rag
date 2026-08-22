# Retriever comparison

- Decision: retain_bm25
- Winner: bm25

| backend | hard gates | non-inferior | hit@5 | MRR | nDCG@5 | critical misses | regressions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | True | True | 0.9375 | 0.6864583333333334 | 0.7397069953821208 | 1.0 | 0 |
| dense | False | False | 0.75 | 0.6275568181818181 | 0.6530286949299621 | 4.0 | 3 |
| rrf | False | False | 0.8125 | 0.6867559523809523 | 0.7038662191964322 | 3.0 | 2 |
