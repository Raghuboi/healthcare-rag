# 005: Retrieval provenance and chunking

Status: DONE. Depends on 004.

Objective: provide a reproducible local retrieval baseline and versioned ingestion identities without requiring online services.

Scope: deterministic product routing, local BM25 over bundled chunks, bounded results, source content hashes, page provenance, deterministic chunk IDs, schema/parser/chunker/embedding fingerprints, deduplication, and atomic migration output.

Done criteria: repeated migration is byte-identical; source/config changes alter fingerprints; empty/duplicate chunks are rejected or removed; answer sources expose stable evidence IDs.

Verify: `uv run pytest -q tests/test_local_pipeline.py tests/test_ingestion.py tests/test_ingestion_cli.py`.
