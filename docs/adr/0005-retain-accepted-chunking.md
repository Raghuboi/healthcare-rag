# 0005: Retain accepted chunking after measured Docling candidates

- Status: Accepted
- Date: 2026-08-22

## Context

The accepted corpus uses deterministic legacy chunks and lexical BM25 retrieval.
A bounded chunking experiment evaluated whether Docling 2.121.0 plus its
HybridChunker could improve retrieval while preserving page and heading
provenance, tokenizer limits, and table structure. The experiment was isolated
from `data/`, used OCR-disabled local parsing, and pinned
`sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` only as the chunk-boundary
tokenizer.

Four candidates were measured on the frozen 55-case deterministic suite:

| candidate | chunks | hard gates | hit@5 | MRR | nDCG@5 | critical misses |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| legacy | 173 | pass | 0.9375 | 0.686458 | 0.739707 | 1 |
| structured-384 | 255 | fail | 0.8750 | 0.605804 | 0.663951 | 2 |
| structured-512 | 219 | fail | 0.8750 | 0.572917 | 0.640884 | 2 |
| structured-768 | 178 | fail | 0.8750 | 0.596949 | 0.652546 | 2 |

All structured candidates preserved page provenance and respected their final
384/512/768-token retrieval-text limits. Docling identified 57, 48, and 36
table chunks respectively, but its default serialized text did not expose a
repeatable Markdown header in those chunks; the experiment flags every such
chunk rather than claiming table coherence.

## Decision

Retain the accepted legacy chunking and its current index fingerprint. Do not
promote any Docling candidate.

- Every structured candidate failed the locked hard gates and increased
  missing critical evidence from one to two cases.
- Every structured candidate reduced hit@5, reciprocal rank, and nDCG@5.
- Table-header coherence was not demonstrated by the current serializer.
- Docling remains an optional, lazily imported experiment profile. It is not a
  default install or runtime dependency and does not mutate accepted data.
- The compact deterministic comparison and candidate fingerprints are retained
  under `artifacts/evals/chunking-comparison/`. Per-candidate build outputs are
  reproducible with `make chunking-experiment` and stay untracked so the public
  submission does not carry redundant generated reports.

## Consequences

The default clone remains credential-free, model-free, and behaviorally
unchanged. The repository gains a reproducible path to reassess structured
chunking without weakening the baseline or losing provenance. Optional
experiments require the `ingestion-docling` dependency group and a first-run
model download; CPU-only PyTorch wheels are pinned through the explicit uv
index to avoid accidental CUDA dependency expansion.

## Reopen triggers

Reopen this decision only if all of the following are available:

- a serializer configuration that preserves or explicitly reconstructs table
  headers with executable coherence tests;
- source-reviewed labels covering the newly missed evidence cases;
- a candidate that passes all hard gates and is non-inferior to legacy on
  hit@5, MRR, nDCG@5, duplicate evidence, and critical misses; and
- an independently reviewed package/model license and runtime-cost update.
