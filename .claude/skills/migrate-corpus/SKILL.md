---
name: migrate-corpus
description: Explicit legacy-to-canonical chunk migration workflow with atomic writes and no destructive changes.
---

Explicit legacy-to-canonical chunk migration workflow with atomic writes and
no destructive changes.

## Trigger

- "migrate chunks", "convert legacy corpus", "re-provision canonical records".

## Prerequisites

- Read `healthcare_rag/ingestion/AGENTS.md`; confirm the source file is a
  reviewed legacy chunk file and the target product is supported
  (`lipitor` or `metformin`).

## Steps

1. Record the source SHA and source file hash (`content_sha256`).
2. Run the explicit migration to a NEW path (never in-place):
   `uv run healthcare-rag-migrate-chunks <legacy.json> <source.pdf> /tmp/out.json --product <product>`.
3. Verify the output: canonical `ChunkRecord` fields, stable evidence IDs,
   provenance fields, and fingerprint consistency.
4. Run `make eval` to confirm retrieval behavior is unchanged or measured.
5. Only after review, replace the bundled corpus file via a normal commit
   (never silently overwrite `data/`).

## Output

`artifacts/migrate-corpus/report.json` or a plan entry: input hash, command,
output hash, eval diff summary.

## STOP conditions

- Provenance mapping is uncertain; the command would overwrite bundled data;
  eval shows a red safety case change or failure-monotonicity regression.

## Never automatically

- Never run a destructive migration or rewrite bundled corpus files without a
  reviewed plan and explicit approval.
