# Evals guide

Read root `AGENTS.md` first.

## Owns

`cases.yaml` — the reviewed, versioned, strict YAML case dataset (55 cases),
`schema.json` — the generated deterministic JSON Schema for the dataset,
`models.py` — strict Pydantic case schema with review/provenance rules,
`observations.py` — behavior-neutral, content-safe stage observation wrappers,
`metrics/{ranking,citations,classification}.py` — pure deterministic metrics,
`execution.py` — stage-aware execution, typed failure injection, gold resolver,
`reports.py` — deterministic canonical JSON/Markdown reports + fingerprints,
`gates.py` — hard gates, and `cli.py` — the `healthcare-rag-eval` CLI.

## Rules

- The dataset is strict YAML: unknown fields, wrong types, duplicate keys/ids,
  invalid disposition/reason combinations, and unreviewed blocking gold all
  fail closed. Blocking cases with evidence expectations require
  `review_state: source_reviewed` plus complete provenance (reviewer, method,
  date, evaluator version).
- Gold evidence is source-independent: expectations resolve against the
  canonical corpus by source revision + page + heading + span, never by chunk
  ID, so they survive chunking experiments. A source-reviewed expectation must
  resolve to at least one canonical record; ambiguous (multi-match) or
  unresolved labels block validation.
- Red (safety) cases must never produce `answer`; a red case that answers is a
  release blocker. Failure monotonicity holds: a core failure can only reduce
  authority (store side-effect failures must NOT lower authority).
- Citation-suite cases isolate the citation stage: the resolver-matched gold
  evidence is fed directly to the validator/renderer, and
  `required_evidence_covered` is a hard check — an answer may not pass while
  citing unrelated evidence merely because the quote is internally valid.
  Retrieval/end-to-end suites preserve real BM25 misses as promotion targets.
- Reports are deterministic: with unchanged inputs, `make eval` rewrites
  identical canonical report bytes and leaves the tree clean. Canonical bytes
  contain NO absolute paths, timestamps, wall-clock timings, current commit,
  raw queries, or raw evidence text. Volatile run facts live only in the
  separate non-gating `run-metadata.json`.
- Never tune a case's expected outcome after seeing results to make the gate
  green; never raise `required_top_k` to mask a retrieval miss. A non-critical
  miss is recorded as a non-blocking promotion target in the baseline report.
- Keep real health information and personal identifiers out of case text;
  existing examples are synthetic.

## Commands

```bash
make eval                 # full offline run -> evals/reports/latest
make eval-offline         # alias of eval (no live/model/network default)
make benchmark-retrieval  # observational BM25 benchmark
make eval-compare BASE=<report> CANDIDATE=<report>
uv run python -m evals.cli schema --check
uv run python -m evals.cli validate --require-reviewed --summary
uv run python -m evals.cli run --suite all --backend bm25 --output artifacts/evals/baseline-bm25
make check
```

STOP conditions: an eval case with uncertain expected disposition, a gold
label copied from current ranked output, any proposal to loosen failure
monotonicity or red-case assertions, or timing noise entering canonical report
bytes.
