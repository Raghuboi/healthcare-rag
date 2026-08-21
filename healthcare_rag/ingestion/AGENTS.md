# Ingestion package guide

Read root `AGENTS.md` first.

## Owns

`schema.py`: the canonical corpus record contract — `ChunkRecord`,
`IndexFingerprint`, `content_sha256`, `make_chunk_id`, `make_index_fingerprint`,
and `convert_legacy_chunks`. `cli.py` exposes the explicit migration command
(`healthcare-rag-migrate-chunks`).

## Rules

- Canonical chunk records are strict, versioned, and carry stable provenance
  (source revision, parser/chunker versions, evidence ID, page references).
- Chunk IDs are deterministic and content-addressed; they never depend on
  in-memory ordering.
- Migrations are explicit and atomic (`_atomic_write`); no automatic
  destructive writes, no in-place rewrites of bundled corpus data.
- The corpus manifest/fingerprint reflects source, schema, and configuration;
  changing chunking requires a reviewed regeneration plus eval re-run.
- Never hardcode a raw health span or identifier in tests or fixtures that is
  not already synthetic.

## Commands

```bash
uv run pytest tests/test_ingestion.py tests/test_ingestion_cli.py -q
uv run healthcare-rag-migrate-chunks data/chunks_lipitor.json docs/lipitor.pdf /tmp/out.json --product lipitor
make eval
```

STOP conditions: uncertain provenance mapping, or any command that would
overwrite bundled `data/` corpus files without a reviewed plan.
