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

## Fresh offline result

Command:

```bash
uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest
uv run python -m tests.evaluation compare-query-planning --output artifacts/evals/query-planning
uv run python -m tests.evaluation verify-baseline
```

Current measured result on the canonical 518-chunk corpus:

| Measure | Result |
| --- | ---: |
| Cases | 92/92 |
| Behavioral hard gates | 70/70 |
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
BM25 over development and the merged blind retrieval holdout. Development
improves, but the planned variant is not promoted on the holdout because MRR
decreases slightly. The report preserves every per-case rank rather than hiding
the trade-off behind aggregate gains.

| Dataset | Cases | Original hit@5 / MRR / nDCG@5 | Planned hit@5 / MRR / nDCG@5 | Decision |
| --- | ---: | ---: | ---: | --- |
| Development | 22 | 0.9545 / 0.7152 / 0.7680 | 1.0000 / 0.7492 / 0.8118 | planned wins |
| Blind holdout | 37 | 0.4865 / 0.3486 / 0.3668 | 0.5135 / 0.3462 / 0.3742 | retain original |

Latency is machine-specific evidence, not an authority gate. The query planner
keeps the original query mandatory and highest-weighted, emits at most three
reviewed variants, and deduplicates by evidence ID.

## Live reference and reranking

The retrieval-only live reference measurement uses a matching hybrid manifest,
the pinned embedding endpoint, and the prepared learned reranker. The benchmark
allows the reranker up to 14 seconds while preserving the required
`14 < 15 < 45` client/stage/request timeout ladder. Provider generation is
proved separately by the rehearsal. With the default Compose stack ready,
rebuild the pinned index before measuring:

```bash
EMBEDDING_BASE_URL=http://127.0.0.1:8001 \
  uv run healthcare-rag index --mode auto --reset --format json

EMBEDDING_BASE_URL=http://127.0.0.1:8001 \
RERANKER_BASE_URL=http://127.0.0.1:8002 \
RERANKER_TIMEOUT_SECONDS=14 \
WEAVIATE_INDEX_MANIFEST=artifacts/weaviate-index/manifest.json \
  uv run python -m tests.evaluation run --suite retrieval --backend reference \
  --output artifacts/evals/reference
```

A fresh index build verified 518 objects, complete finite 1024-dimensional
vector coverage, product counts of 119 Lipitor / 54 metformin / 345 Luxturna,
and index identity
`5c07da8dafc6601e85516b8317c4707364ae2301397e83a5a2b6e2b730808978`.
The reference run uses external `BAAI/bge-reranker-v2-m3` and DeepSeek
`deepseek-v4-flash`; auto mode can use local FlashRank
`ms-marco-TinyBERT-L-2-v2` when the external reranker is unavailable at
startup.

| Dataset | Cases | hit@1 | hit@3 | hit@5 | MRR | nDCG@5 | Rerank MRR delta | Critical misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference development | 22 | 0.7727 | 0.9091 | 1.0000 | 0.8538 | 0.8900 | +0.0492 | 0 |

The external reranker was applied in all 22 cases; every case passed and no
critical evidence was lost. Provider errors in the selected reranker remain
typed retrieval abstentions, never silent skips.

## Dataset ownership

| Dataset | Role | Tuning policy |
| --- | --- | --- |
| `safety.yaml` | reviewed behavior and authority | never weakened to pass |
| `safety_holdout.yaml` | blind behavior holdout | frozen |
| `retrieval.yaml` | development evidence locators and relevance | benchmark only |
| `retrieval_holdout.yaml` | merged blind retrieval benchmark | frozen |
| `grounding.yaml` | exact source support | reviewed source expectations |
| `failures.yaml` | typed failure and cancellation | authority gate |
| `demo.yaml` | rewrite comparison and rehearsal matrix | excluded from accepted run |

Retrieval labels never specify a disposition and therefore cannot grant
permission to answer.

## Baseline and acceptance

`tests/evaluation/baseline.json` is a compact projection of the accepted result. It locks:

- dataset, corpus, evaluator, prompt, and index fingerprints;
- hard-gate totals and unsafe-answer count;
- accepted behavior/citation/retrieval metrics;
- known retrieval misses and blind-holdout summary.

Ordinary runs write ignored artifacts only. To accept intentional evaluator or
corpus drift after human review:

```bash
uv run python -m tests.evaluation eval-accept \
  --report artifacts/evals/latest/report.json \
  --holdout-summary artifacts/evals/query-planning/report.json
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
