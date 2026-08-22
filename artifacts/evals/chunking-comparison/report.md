# Chunking experiment comparison

- Decision: retain_legacy
- Winner: None

| candidate | hard gates | non-inferior | hit@5 | MRR | nDCG@5 | chunks |
| --- | --- | --- | --- | --- | --- | --- |
| legacy | True | True | 0.9375 | 0.6864583333333334 | 0.7397069953821208 | 173 |
| structured-384 | False | False | 0.875 | 0.6058035714285714 | 0.6639507889556063 | 255 |
| structured-512 | False | False | 0.875 | 0.5729166666666666 | 0.6408838985538224 | 219 |
| structured-768 | False | False | 0.875 | 0.5969494047619048 | 0.6525463742873523 | 178 |
