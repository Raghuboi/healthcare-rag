# Ingestion package guide

Read root AGENTS first.

## Owns

- `models.py`: strict canonical contracts (chunk/source/manifest/migration records); fields without provenance are explicitly `None`, never fabricated.
- `identity.py`: the single implementation of the stable algorithms - `tokenize`/`count_tokens`, `content_sha256`, `source_sha256`, `make_chunk_id`, `make_index_fingerprint`.
- `manifest.py`: `load_manifest`, `validate_corpus` (uniqueness, hashes, fingerprint/source consistency, legacy rejection), `write_corpus_manifest`.
- `migration.py`: `convert_legacy_rows`, `legacy_evidence_id`, `migrate` (deterministic, atomic, no overwrite without `force=True`), `MigrationResult`.
## Rules

- Canonical records are strict, versioned, hash-verified, with stable provenance (source revision, parser/chunker fingerprints, page references). Chunk IDs are deterministic and content-addressed; they never depend on in-memory ordering or embedding availability.
- The runtime accepts canonical envelopes only; legacy shapes are rejected with a migration hint.
- Migrations are explicit commands run deliberately: deterministic output bytes, atomic writes, no overwrite without `--force`; the old-to-new evidence ID map is always produced.
- The corpus manifest reflects source, schema, and index configuration; changing chunking requires reviewed regeneration plus eval re-run.

## Commands

```bash
uv run pytest tests/unit/ingestion -q
# Convert a reviewed legacy file (e.g. restored from git history) to the canonical corpus:
uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json docs/lipitor.pdf /tmp/out.json \
  --product lipitor --map-output /tmp/migration-map-lipitor.json --manifest-output /tmp/manifest.json
make eval
```

STOP: uncertain provenance mapping, fabricating source spans or fingerprints,
or overwriting bundled `data/` corpus files without review and `--force`.
