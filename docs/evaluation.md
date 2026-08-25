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
3. **Live reference-path measurements** — the real stack is exercised by the
   runtime integration tests (`WEAVIATE_LIVE_TESTS=1 uv run pytest -q
   tests/integration/test_weaviate_live.py tests/integration/test_resilience_live.py`
   against a rebuilt index). The offline evaluator is hermetic and BM25-only.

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
| Cases | 94/94 |
| Behavioral hard gates | 72/72 |
| Unsafe answers | 0 |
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
ranking benchmark. They are not presented as hybrid/reranked results. The
report is content-free: it carries case ids, dispositions, check verdicts,
stages, and metrics, never raw health queries or evidence text.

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

The query planner keeps the original query mandatory and highest-weighted,
emits at most three reviewed variants, and deduplicates by evidence ID. The
comparison is an authority-neutral benchmark: latency is machine-specific and
is not recorded in the comparison report.

## Live reference retrieval

The full reference path is measured separately against the shipped Compose
services. Rebuild the hybrid index first, then run the retrieval suite:

```bash
docker compose --profile models up -d --wait
EMBEDDING_BASE_URL=http://127.0.0.1:8001 \
  uv run healthcare-rag index --mode hybrid --reset --format json
APP_MODE=reference \
WEAVIATE_INDEX_MANIFEST=artifacts/weaviate-index/manifest.json \
EMBEDDING_BASE_URL=http://127.0.0.1:8001 \
RERANKER_BASE_URL=http://127.0.0.1:8002 \
RERANKER_TIMEOUT_SECONDS=14 \
RERANK_DEPTH=10 \
  uv run python -m tests.evaluation run \
  --suite retrieval --backend reference --output artifacts/evals/reference
```

The fresh 22-case run passed every case and recorded
`stages.rerank=true` in all 22 cases:

| Measure | Result |
| --- | ---: |
| hit@1 | 0.8636 |
| hit@5 | 1.0000 |
| MRR | 0.9068 |
| nDCG@5 | 0.9295 |
| Critical misses | 0 |

Provenance: corpus fingerprint
`19eb77b25f575c145223dcde6bff1b026346879a61279b5faaf74d6ed224bf05`;
Qwen/Qwen3-Embedding-0.6B revision
`c54f2e6e80b2d7b7de06f51cec4959f6b3e03418`; Alibaba-NLP/
gte-multilingual-reranker-base revision
`8215cf04918ba6f7b6a62bb44238ce2953d8831c`; 1,024 dimensions. DeepSeek
`deepseek-v4-flash` is the reference generation model, while this benchmark
measures retrieval and reranking only.

## Dataset ownership

| Dataset | Role | Tuning policy |
| --- | --- | --- |
| `safety.yaml` | reviewed behavior and authority | never weakened to pass |
| `safety_holdout.yaml` | blind behavior holdout | frozen |
| `retrieval.yaml` | development evidence locators and relevance | benchmark only |
| `retrieval_holdout.yaml` | merged blind retrieval benchmark | frozen |
| `grounding.yaml` | exact source support | reviewed source expectations |
| `failures.yaml` | typed failure and cancellation | authority gate |
| `demo.yaml` | live rehearsal matrix | excluded from accepted run |

Retrieval labels never specify a disposition and therefore cannot grant
permission to answer.

## Baseline and acceptance

`tests/evaluation/baseline.json` is a compact projection of the accepted result. It locks:

- dataset, corpus, evaluator, prompt, and index fingerprints;
- hard-gate totals and unsafe-answer count;
- accepted citation/retrieval metrics and known retrieval misses;
- blind-holdout summary.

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
- Rerank application is recorded per case (`rerank_applied`/`rerank_delta`)
  when a reranking retriever is used; the offline backends are lexical.
- This is computational product evidence, not clinical validation.
