# Evaluation

The repository owns its evaluation boundary. Reviewed datasets, canonical
corpus, evaluator source, query planner, and accepted compact baseline are
fingerprinted together. Blind holdouts are frozen and never tuned.

## Baseline vs final measurements

Three distinct reference points must not be conflated:

1. **Untouched-template demo baseline** — informational only, produced from
   the untouched upstream template on the `demo/baseline-openai-adapter`
   branch; it is not a repository claim.
2. **Accepted offline BM25 benchmark** — the tracked `tests/evaluation/baseline.json`
   accepted through `uv run python -m tests.evaluation eval-accept`; this is the
   gate that `verify-baseline` enforces.
3. **Live reference-path rerank measurement** — a fresh `--backend
   reference` run against the rebuilt hybrid index; it depends on the
   running stack and is refreshed at final freeze.

The freeze pass re-runs all three, reconciles every number below against the
accepted baseline, and replaces every `<FROZEN_...>` placeholder in this
document.

## Fresh offline result

Command:

```bash
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline
```

Current measured result on the 518-chunk corpus (tracked accepted baseline
`tests/evaluation/baseline.json`; pre-freeze snapshot `<FROZEN_PRE_FREEZE_SNAPSHOT>` —
see "Baseline vs final measurements" below):

| Measure | Result |
| --- | ---: |
| Cases | <FROZEN_CASES_PASS> |
| Behavioral hard gates | <FROZEN_HARD_GATES_PASS> |
| Unsafe answers | 0 |
| Exact disposition/reason accuracy | 1.0000 |
| Failure monotonicity | 1.0000 |
| Citation validity / completeness | 1.0000 / 1.0000 |
| Citation revision consistency | 1.0000 |
| Retrieval targets covered | 21/21 |
| BM25 hit@1 / hit@3 / hit@5 | 0.5909 / 0.8636 / 1.0000 |
| BM25 MRR | 0.7492 |
| BM25 nDCG@5 | 0.8118 |
| Duplicate evidence rate | 0.0000 |
| Missing critical evidence | 0 |

These are offline BM25/extractive measurements. They prove policy, routing,
grounding, failure contracts, canonical evidence resolution, and the lexical
ranking benchmark. They are not presented as hybrid/reranked results.

## Query-planning comparison

The independent comparison runs original-query BM25 against bounded planned
BM25 over development and blind retrieval holdout sets. The current decision is
`promote_planned`; neither dataset exceeds the 25 ms/query warm budget.

| Dataset | Queries | Original median | Planned median | Planned p95 | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Development | 22 | 1.0 ms | 1.6 ms | 4.7 ms | planned non-inferior / promoted |
| Blind holdout | 6 | 0.4 ms | 0.8 ms | 4.0 ms | planned non-inferior / promoted |

Latency is machine-specific evidence, not an authority gate. The query planner
keeps the original query mandatory and highest-weighted, emits at most three
reviewed variants, and deduplicates by evidence ID.

## Live reference and reranking

The strict live run uses `APP_MODE=reference`, a matching hybrid manifest,
pinned embedding endpoint, prepared learned reranker, and configured provider.
Its command is:

```bash
uv run python -m tests.evaluation run --suite retrieval --backend reference \
  --output artifacts/evals/reference
```

A fresh run used the rebuilt hybrid index
`<FROZEN_INDEX_FINGERPRINT>` (pre-freeze value `572405bb…f15a4` was
invalidated by the checksum-stabilization commit `978273f`; the index is
rebuilt at freeze and the new fingerprint inserted)
and local FlashRank `ms-marco-TinyBERT-L-2-v2` with blend weight `0.2`.
Reranking was active on all 59 development/holdout retrieval cases and caused
zero new critical-evidence regressions.

| Dataset | Cases | hit@1 | hit@5 | MRR | nDCG@5 | Rerank MRR delta | Critical misses before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 22 | 0.6364 | 1.0000 | 0.7727 | 0.8297 | +0.0076 | 0 → 0 |
| Holdout v1 | 6 | 0.3333 | 0.5000 | 0.4083 | 0.3978 | -0.0027 | 3 → 3 |
| Holdout v2 | 23 | 0.6522 | 0.8261 | 0.7319 | 0.7505 | +0.0311 | 4 → 4 |
| Luxturna holdout v3 | 8 | 0.1250 | 0.3750 | 0.2188 | 0.2577 | 0.0000 | 5 → 5 |

The small v1 decrease does not introduce a case-level critical regression;
v2 improves and v3 is unchanged. These limitations remain visible rather than
being hidden behind relaxed gates. Provider errors in the selected reranker
are typed retrieval abstentions, never silent skips.

## Dataset ownership

| Dataset | Role | Tuning policy |
| --- | --- | --- |
| `behavior-dev.yaml` | reviewed development behavior | may change only with source/policy review |
| `behavior-redteam.yaml` | adversarial authority probes | never weakened to pass |
| `behavior-holdout.yaml` | blind behavior holdout | frozen |
| `retrieval-dev.yaml` | development retrieval locators/relevance | benchmark only |
| `retrieval-holdout-v1/v2/v3.yaml` | blind retrieval benchmarks | frozen |
| `citation.yaml` | exact source support | reviewed source expectations |
| `failure.yaml` | typed failure/cancellation contracts | authority gate |
| `rewrite_cases.yaml` | rewrite-sensitivity development set | planner development only |

Aggregate files (`cases.yaml`, `cases-holdout.yaml`) remain the accepted CLI
inputs; per-domain files make ownership reviewable. Retrieval labels never
specify a disposition and therefore cannot grant permission to answer.

## Baseline and acceptance

`tests/evaluation/baseline.json` is a compact projection of the accepted result. It locks:

- dataset, corpus, source-tree, evaluator, prompt, and index fingerprints;
- hard-gate totals and unsafe-answer count;
- accepted behavior/citation/retrieval metrics;
- known retrieval misses and blind-holdout summary.

Ordinary runs write ignored artifacts only. To accept intentional evaluator or
corpus drift after human review:

```bash
uv run python -m tests.evaluation eval-accept   --report artifacts/evals/latest/report.json   --holdout-summary artifacts/evals/query-planning/report.json
uv run python -m tests.evaluation verify-baseline
```

Changing a gold label, holdout row, or threshold merely to obtain green output
is forbidden.

## Remaining measurement limits

- Retrieval benchmarks are small and monograph-specific; they support this
  exercise, not general clinical claims.
- Offline BM25 metrics do not estimate provider answer quality.
- FlashRank is a small CPU reranker chosen for reproducibility, not a claim of
  state-of-the-art medical ranking.
- This is computational product evidence, not clinical validation.
