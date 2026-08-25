# Mutation probes

`test_mutation_probes.py` verifies that five dangerous source changes are rejected by the compact test suite. Each probe copies `healthcare_rag/`, `tests/`, and `data/` into a temporary directory, proves its focused control tests pass, applies one mutation to the copy, and proves the same tests fail. The checkout is never modified.

| Protected behavior | Mutated owner | Focused proof |
| --- | --- | --- |
| Urgent requests outrank other policy rules | `healthcare_rag/safety/rules.py` | `tests/unit/test_safety.py` |
| Every quote is an exact evidence span | `healthcare_rag/validation.py` | `tests/unit/test_validation.py` |
| Higher fused scores rank first | `healthcare_rag/retrieval/ranking.py` | `tests/unit/test_retrieval.py` |
| Accepted-baseline drift fails verification | `tests/evaluation/comparison.py` | `tests/test_evaluation.py` |
| Retrieval failures become abstentions | `healthcare_rag/application/service.py` | `tests/unit/test_runtime.py` |

Run all probes with:

```bash
uv run pytest -q tests/mutation
```

A probe also fails if its protected source snippet no longer appears exactly once. That makes refactors update the mutation contract explicitly instead of silently dropping coverage.
