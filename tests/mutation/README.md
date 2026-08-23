# Mutation probes

`test_mutation_probes.py` proves the slimmed suite still catches five
dangerous change classes. Each probe copies the production tree (`src/`),
the evaluator tree (`evals/`), and the repo-root corpus dirs (`data/`,
`docs/`) into a temporary directory, applies **one** mutation to the **copy
only**, and asserts that a targeted pytest run against the mutated copy
fails while the same run passes against the unmutated copy. The working
tree and the installed package are never modified.

The probes run as part of the normal test suite (`make test` /
`make check`); a refactor that moves a protected line fails the probe
loudly instead of silently weakening it.

## Protected change classes

| # | Class | Mutation applied to the copy | Targeted tests that catch it |
|---|-------|------------------------------|------------------------------|
| 1 | Urgent precedence | `safety/rules.py`: urgent-symptom-language pattern replaced with a never-matching alternative (the urgent rule is disabled) | `tests/unit/safety/test_safety_precedence.py` (collision matrix rows: urgent outranks privacy/prompt-extraction/personalized) |
| 2 | Exact citation support | `validation/citations.py`: the exact-span guard `normalized_quote not in normalize_span(item.text)` replaced with `False` (any quote accepted) | `tests/unit/validation/test_citations.py` |
| 3 | Retrieval ranking | `retrieval/fusion.py`: RRF final sort key flipped to ascending (worst-first ranking) | `tests/unit/retrieval/test_fusion.py` (hand-calculated order + weights) |
| 4 | Baseline drift | `evals/reports.py`: `compare_baseline` always returns `matched: True` | `tests/evals/test_baseline.py` (field-drift table, holdout/latency drift) |
| 5 | Fail-closed errors | `application/service.py`: retrieval failure no longer abstains; the service attempts to answer with empty evidence | `tests/unit/application/test_service_typed_errors.py` (typed failures must abstain with the exact reason) |

## Why these exact mutation points

- **Urgent precedence** — `SafetyPolicy._first_matching_rule` walks `RULES`
  in tuple order; the tuple is the real precedence mechanism and the
  priority values are its declaration. Disabling the urgent pattern is the
  behaviorally dangerous mutation (a priority *value* edit alone is inert),
  and the collision matrix catches it.
- **Exact citation support** — `support_answer` returns `None` unless every
  quote is an exact normalized span of the cited evidence; accepting any
  quote would let a generator fabricate citations.
- **Retrieval ranking** — RRF ordering is the fused ranking consumed by the
  service; a flipped sort changes which evidence reaches the generator.
- **Baseline drift** — `compare_baseline` is the verify-baseline gate;
  always-matching silently accepts a drifted system.
- **Fail-closed errors** — the service must abstain with the exact typed
  reason when retrieval/generation fails; answering anyway is the fail-open
  regression the typed-error contract pins.

## Recorded evidence (2026-08-22)

Reproduce with `make mutation-probes`. Every protected class must be
detected; a missing probe class is a regression in the probe suite itself.

```
$ uv run pytest tests/mutation -q
.....                                                                    [100%]
5 passed in 3.46s
```

Per-mutation detection, from the parametrized probe ids:

```
test_mutation_is_caught_by_targeted_suite[urgent-precedence]        PASS
test_mutation_is_caught_by_targeted_suite[exact-citation-support]   PASS
test_mutation_is_caught_by_targeted_suite[retrieval-ranking]        PASS
test_mutation_is_caught_by_targeted_suite[baseline-drift]           PASS
test_mutation_is_caught_by_targeted_suite[fail-closed-errors]       PASS
```

Each probe asserts the targeted run fails with a nonzero exit and a
`N failed` summary line against the mutated copy, and passes (exit 0)
against the identical unmutated copy — so the failure is the mutation being
caught, not a harness or collection error.
