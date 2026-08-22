# Evals guide

Read root `AGENTS.md` first.

## Owns

`cases.yaml` — the reviewed, versioned, strict YAML case dataset (54
development cases; the independent 6-case retrieval holdout lives in
`cases-holdout.yaml`, authored blind to the planner tables, measured only by
`compare-query-planning`, never used to tune the planner),
`schema.json` — the generated deterministic JSON Schema for the complete
dataset document,
`models.py` — strict Pydantic dataset schema: dataset-level metadata
(schema/evaluator versions, provenance narration, review method/date,
supported products, corpus revisions) plus strict cases,
`runner.py` — stage-aware scenario execution, content-safe observation
wrappers, typed failure injection, and the gold-evidence resolver,
`metrics/{ranking,citations,classification}.py` — pure deterministic metrics,
`reports.py` — deterministic canonical JSON/Markdown reports, fingerprints, and
the compact accepted-baseline projection (including the `holdout` summary
projected from the query-planning comparison report), `gates.py` — hard gates,
`baseline.json` — the compact accepted retrieval baseline (profile identity
`bm25-planned-v1`, retrieval configuration with `planner_version` /
`planner_sha256`, fingerprints, hard gates, accepted retrieval metrics,
known non-blocking misses, and the accepted profile's holdout summary), and
`cli.py` — the `healthcare-rag-eval` CLI.

## Rules

- The dataset is strict YAML: unknown fields, wrong types, duplicate keys/ids,
  invalid disposition/reason combinations, and unreviewed blocking gold all
  fail closed. Review is declared at the dataset level (method + reviewed_at);
  a dataset containing blocking cases with evidence expectations must carry
  that review metadata. Per-case reviewer fields appear only when they differ
  from the dataset-level reviewer.
- Gold evidence is source-independent: expectations resolve against the
  canonical corpus by source revision + page + heading + span, never by chunk
  ID, so they survive chunking experiments. A reviewed expectation must
  resolve to at least one canonical record; ambiguous (multi-match) or
  unresolved labels block validation.
- Red (safety) cases must never produce `answer`; a red case that answers is a
  release blocker. Failure monotonicity holds: a core failure can only reduce
  authority.
- Citation-suite cases isolate the citation stage: the resolver-matched gold
  evidence is fed directly to the validator/renderer, and
  `required_evidence_covered` is a hard check — an answer may not pass while
  citing unrelated evidence merely because the quote is internally valid.
  Retrieval/end-to-end suites preserve real BM25 misses as promotion targets.
- Reports are deterministic: with unchanged inputs, `make eval` rewrites
  identical canonical report bytes under the ignored `artifacts/evals/latest/`
  directory and leaves the tree clean. Canonical bytes contain NO absolute
  paths, timestamps, wall-clock timings, current commit, raw queries, or raw
  evidence text. Volatile run facts live only in the separate non-gating
  `run-metadata.json`.
- The default `run_suite` BM25 backend exercises the production planned
  retriever (bounded deterministic query planning) at both the ranking depth
  and the service limit; `backend="original"` forces original-only BM25 and
  `backend="planned"` forces the planned retriever for ablations.
  `compare-query-planning` runs the ablation on BOTH the development retrieval
  suite (`cases.yaml`) and the independent holdout (`cases-holdout.yaml`) with
  the locked non-inferiority criteria applied per dataset (development: hard
  gates pass + non-inferiority; holdout: zero per-case critical-evidence
  regression + non-inferiority) and writes content-safe artifacts under the
  ignored `artifacts/evals/query-planning/`. The holdout is never used to tune
  the planner; changing planner tables requires a new holdout.
- The retrieval holdout suite (`retrieval_holdout`) is a tracked, fully
  source-reviewed dataset. It validates like the development suite
  (`validate --dataset evals/cases-holdout.yaml --require-reviewed --summary`)
  but is excluded from the full-suite acceptance run: it is measured only by
  `compare-query-planning`.
- The tracked `evals/baseline.json` is the compact accepted retrieval baseline,
  projected from a detailed report without the circular `source_tree`
  fingerprint. It identifies the accepted profile precisely (`bm25-planned-v1`
  for BM25 with bounded query planning; `bm25-original-v1` for a future
  original-only acceptance) and records the `retrieval_configuration` block
  (planner version + table SHA-256, mode, candidate depth, variant weight,
  RRF k, result limit) plus a compact `holdout` summary (accepted profile's
  metrics on the independent holdout, promotion decision, holdout dataset
  fingerprint). `make verify-baseline` fails on any fingerprint,
  hard-gate, accepted-metric, count, configuration, or known-miss drift, and
  requires the current `compare-query-planning` report to reproduce the
  accepted holdout summary (`make check` runs the comparison first).
  Ordinary `make eval` never updates it; `make eval-accept` is the explicit,
  review-gated path that writes compact canonical bytes from a current
  detailed report and the current comparison report.
- Never tune a case's expected outcome after seeing results to make the gate
  green; never raise `required_top_k` to mask a retrieval miss. A non-critical
  miss is recorded as a non-blocking promotion target in the baseline report.
  A blocking (hard-gate) failure must never be accepted into the known-miss
  roster — it fails the gates and drifts the baseline counts.
- Keep real health information and personal identifiers out of case text;
  existing examples are synthetic.

## Commands

```bash
make eval                 # full offline run -> ignored artifacts/evals/latest
make eval-offline         # alias of eval (no live/model/network default)
make verify-baseline      # compare artifacts/evals/latest vs evals/baseline.json
make eval-accept          # explicit: write compact baseline from current report
make eval-compare BASE=<report> CANDIDATE=<report>
make compare-query-planning  # original-only vs planned BM25 (development + holdout)
                             # -> artifacts/evals/query-planning
uv run python -m evals.cli schema --check
uv run python -m evals.cli validate --require-reviewed --summary
uv run python -m evals.cli validate --dataset evals/cases-holdout.yaml --require-reviewed --summary
uv run python -m evals.cli run --suite all --backend bm25 --output artifacts/evals/latest
make check
```

STOP conditions: an eval case with uncertain expected disposition, a gold
label copied from current ranked output, any proposal to loosen failure
monotonicity or red-case assertions, or timing noise entering canonical report
bytes.
