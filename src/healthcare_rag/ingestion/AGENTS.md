# Ingestion package guide

Read root `AGENTS.md` first.

## Owns

The canonical corpus format and the explicit migration toolchain:

- `models.py`: strict canonical contracts — `ChunkRecord`, `SourceSpan`,
  `IndexFingerprint`, `CorpusSource`, `CanonicalCorpusFile`,
  `ProductManifestEntry`, `CorpusManifest`, `MigrationMapEntry`, `MigrationMap`.
  Fields without provenance (embedding fingerprint/model, source span) are
  explicitly `None`; they are never fabricated.
- `identity.py`: the single implementation of every stable algorithm —
  `tokenize`/`count_tokens` (shared with the retrieval index), `content_sha256`,
  `source_sha256`, `make_chunk_id` (embedding-free lexical identity), and
  `make_index_fingerprint`.
- `manifest.py`: `load_manifest`, `validate_corpus` (uniqueness, content/source
  hashes, fingerprint and source-document consistency, legacy rejection),
  `write_corpus_manifest`; typed `ManifestError`/`CorpusValidationError` with
  content-free messages.
- `migration.py`: `convert_legacy_rows`, `legacy_evidence_id` (migration-only
  reproduction of the legacy runtime evidence ID), `migrate` (deterministic,
  atomic, no overwrite without `force=True`), `MigrationResult`.
- `chunking.py`: `ChunkingConfig`, `load_config`/`load_configs`,
  `candidate_index_fingerprint` — used by the optional structured-chunking
  experiment.
- `cli.py`: `healthcare-rag-migrate-chunks` explicit migration command.

## Rules

- Canonical records are strict, versioned, hash-verified, and carry stable
  provenance (source revision, parser/chunker fingerprints, page references).
- Chunk IDs are deterministic and content-addressed; they never depend on
  in-memory ordering or embedding availability.
- The runtime accepts canonical envelopes only; legacy row shapes are rejected
  by validation with a migration hint.
- Migrations are explicit commands run deliberately: deterministic output
  bytes, atomic writes, and a hard refusal to overwrite existing outputs
  without `--force`. The old-to-new evidence ID map is always produced.
- The corpus manifest reflects source, schema, and index configuration;
  changing chunking requires a reviewed regeneration plus eval re-run.
- Never hardcode a raw health span or identifier in tests or fixtures that is
  not already synthetic.

## Commands

```bash
uv run pytest tests/unit/ingestion -q
uv run pytest tests/integration/test_corpus_manifest.py -q
uv run healthcare-rag-migrate-chunks --help
# Convert a legacy file (e.g. restored from git history) into the canonical corpus:
uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json docs/lipitor.pdf \
  /tmp/out.json --product lipitor \
  --map-output /tmp/migration-map-lipitor.json --manifest-output /tmp/manifest.json
make eval
```

STOP conditions: uncertain provenance mapping, fabricating source spans or
embedding fingerprints, or any command that would overwrite bundled `data/`
corpus files without explicit review and `--force`.
