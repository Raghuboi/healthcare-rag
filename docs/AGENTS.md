# Docs guide

Read root `AGENTS.md` first.

## Owns

- `docs/adr/` — accepted architecture decisions (0001 product boundary,
  0002 fail-closed flow, 0003 reproducible local baseline, 0004 measured
  retrieval scope, 0005 retained accepted chunking, 0006 retained BM25 after
  dense/RRF, 0007 rejected CrossEncoder promotion, 0008 eval orchestration)
  with context, decision, consequences, alternatives, and reopen triggers.
  ADRs do not repeat implementation instructions.
- `docs/evaluation.md` — the accepted retrieval profile (BM25 with bounded
  deterministic query planning) and the measured rejections (chunking, dense,
  RRF, reranking, eval orchestration). Keep it consistent with
  `evals/baseline.json` and the ADRs.
- `docs/*.pdf` — the bundled source monographs (also packaged into the wheel).

## Rules

- Evidence records exact commands and exit codes; never claim a command ran
  when only a source audit occurred.
- Keep real health information and personal identifiers out of reports,
  screenshots, and the evaluation document; existing examples are synthetic.
- The evaluation document and ADRs must match current repository state;
  update them when the code, eval baseline, or dependencies change materially.
- Never fabricate links, access checks, or verification that was not performed.

## Commands

```bash
make eval
make verify-baseline
make check
uv run pytest tests/integration -q
```
