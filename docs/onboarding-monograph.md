# Onboarding a monograph: the repeatable contract

This document is the onboarding contract for adding a third (or later)
monograph product to the canonical corpus. It is deliberately **documented,
not implemented as a one-command pipeline**: each stage keeps a human review
gate, and the existing deterministic commands (migration, manifest
regeneration, index reconciliation) are the executable pieces the operator
composes.

> **How the third monograph (Luxturna) was onboarded.** The Luxturna corpus
> (345 chunks) was processed with a pinned Docling pipeline **outside the
> runtime** — the same parser/chunker fingerprints the runtime accepts
> (`docling-2` / `hybrid-1`, 512-token target / 64-token overlap) — reviewed
> chunk-by-chunk, and migrated into the canonical envelope with
> `healthcare-rag-migrate-chunks`. The process below is the documented
> contract that run followed; it is not yet a one-command tool. (A future
> ingest command may appear in `src/healthcare_rag/ingestion/`; when it
> lands, this document will reference it directly.)

Scope: onboarding is for **official product monographs** only. The assistant
is a bounded product-information assistant, not a general RAG framework; an
unreviewed document, a summary, or a broad disease article is out of scope.
Broad disease terms never route automatically.

## 0. Catalog contract first

Every product starts as a reviewed catalog decision:

1. Add the `Product` enum member in
   `src/healthcare_rag/domain/products.py` (stable wire id; renaming later is
   cross-cutting).
2. Add the `ProductCatalogEntry` in
   `src/healthcare_rag/domain/product_catalog.py`:
   - `product_id` — the stable id, which must be its own direct alias;
   - `display_name` / `generic_name` — user-facing names;
   - `aliases` — the **complete** direct-routing vocabulary (must mirror the
     reviewed routing boundary in `safety/routing.py`; broadening requires
     the ADR-0001 review);
   - `non_aliases` — explicit terms that must never route to this product
     (e.g. for Luxturna: `retinitis pigmentosa`, `inherited retinal
     dystrophy`, `RPE65`, `gene therapy`);
   - `source_filename`, `source_sha256`, `source_revision` — declared source
     identity (verified against the tracked corpus by the packaging tests);
   - `chunk_filename` — the canonical chunk envelope name;
   - `weaviate_filter_value` — the index filter/tenant key used by index
     reconciliation (today equal to the product id).
3. The catalog validates at import: lowercase, disjoint, id-inclusive
   vocabulary. A product with no entry, or an entry with no product, is a
   broken state.

## 1. Source acquisition

- Acquire the **official monograph** (e.g. the Canadian product monograph
  PDF) and save it as `corpus/sources/<product_id>.pdf`.
- Record the exact bytes: `sha256sum` gives the source hash; the 16-character
  prefix is the `source_revision`. These values go into the catalog entry and
  are verified by the runtime against the tracked file, so the shipped bytes
  and the declared identity can never drift.
- The source PDF is a reviewed deliverable: no automatic refresh, no
  unreviewed replacement.

## 2. Parsing and chunking

- Parse with the reviewed parser (`docling-2` fingerprint) and chunk with the
  reviewed chunker (`hybrid-1`, target 512 / overlap 64) so the resulting
  `parser_fingerprint` and `chunker_fingerprint` agree with the accepted
  index configuration.
- Produce one canonical envelope (schema version 1) with the
  `ChunkRecord` provenance fields: stable `chunk_id`, `content_sha256`,
  `heading_path`, `page_numbers`, `source_span`, `token_count`. Identity is
  computed by `healthcare_rag.ingestion.identity`; never fabricate fields
  whose source is unavailable (embedding provenance, spans) — they stay
  `None`.
- The canonical envelope lands at `corpus/chunks/<chunk_filename>`.
- If the source is a legacy chunk array (not yet in the canonical envelope),
  migrate it with `healthcare-rag-migrate-chunks`, which writes the
  envelope and regenerates the manifest transactionally:

  ```bash
  uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json corpus/sources/lipitor.pdf \
    corpus/chunks/chunks_lipitor.json --product lipitor \
    --map-output corpus/chunks/migration-map-lipitor.json \
    --manifest-output corpus/manifest.json
  ```

## 3. Review

- Human review of the chunked content before it is canonical: the chunks are
  the exact evidence surface the assistant may cite, so errors here are
  product-safety errors.
- Review the routing vocabulary (aliases/non-aliases) and the safety boundary
  with the same ADR-0001 review the original products received. Direct
  aliases route; broad disease terms and symptom language never route
  automatically — they produce clarification or unsupported outcomes.

## 4. Manifest

- Regenerate the corpus manifest over the corpus root:

  ```bash
  uv run python - <<'PY'
  from pathlib import Path
  from healthcare_rag.ingestion.manifest import write_corpus_manifest, load_manifest
  from healthcare_rag.ingestion.models import IndexFingerprint
  old = load_manifest(Path("corpus/manifest.json"))
  write_corpus_manifest(Path("corpus"), Path("corpus/manifest.json"), old.index_fingerprint)
  PY
  ```

- The manifest is fail-closed: it must cover every catalog product, every
  canonical file must match its fingerprints, every chunk id must be
  recomputable, and the source documents must match the declared hashes.
- The `corpus_fingerprint` is computed over chunk-file **basenames** and
  digests, so it is stable across layout moves and is pinned by the accepted
  eval baseline.

## 5. Eval template

- Add product behavior/retrieval cases to the eval datasets (`evals/cases.yaml`
  family) following the existing case schema: disposition, exact evidence
  expectations, and retrieval targets with `required_top_k`.
- Run the deterministic suite and the query-planning comparison, then review
  the baseline drift with `make verify-baseline`; accepting a new baseline is
  an explicit, independent-review step (`make eval-accept`), never an
  automatic one.
- Add a blind retrieval holdout for the new product
  (`evals/retrieval-holdout-v3.yaml` is the Luxturna precedent) — authored
  blind, frozen, and leak-checked by the fingerprint gate.

## 6. Index reconciliation inputs

- The Weaviate index reconciliation consumes, per product: the product id,
  the declared `weaviate_filter_value`, the canonical chunk records (ids,
  content hashes, headings, pages), the source revision, and the manifest
  index fingerprint. Reconciliation is idempotent: re-running it over
  unchanged corpus bytes must be a no-op, and any change in chunk identity or
  source revision must be detectable before objects are written.
- The local BM25 index derives from the same canonical records, so the local
  and remote indexes share one identity contract.

## 7. Packaging

- The corpus root (`corpus/`) is force-included into the wheel
  (`pyproject.toml` `force-include`) and copied into the container
  (`Dockerfile`); the settings resolver finds the same corpus root in
  checkout, editable install, wheel, and container — there is no separate
  data/docs lookup.
- `scripts/smoke_wheel.py` proves the packaged CLI, doctor, and offline eval
  resolve the packaged corpus and report the accepted corpus fingerprint.

## 8. Ingestion tool

The repository ships an optional, reproducible ingestion command that parses
an official monograph PDF with the same pinned Docling pipeline that produced
the canonical corpus (docling-slim 2.121, docling-ibm-models,
opencv-python-headless, scipy; chunk target 512, overlap 64, tokenizer
`sentence-transformers/all-MiniLM-L6-v2`, `merge_peers`,
`repeat_table_header`, OCR disabled, table structure enabled):

```bash
# one-time: heavy ML stack, never in the default install
uv sync --locked --group ingestion-docling

# parse the official PDF into the migrate CLI's legacy rows shape
healthcare-rag-ingest-monograph corpus/sources/<product_id>.pdf \
  --product <product_id>
```

- Output: the legacy chunk-row JSON array (`id`/`text`/`contextualized`/
  `metadata.headings`/`page_numbers`) that `healthcare-rag-migrate-chunks`
  consumes, written to `artifacts/ingestion/legacy_rows_<product_id>.json`
  by default. The command never writes into `corpus/`.
- First run downloads the tokenizer and table-structure models into the
  Hugging Face cache; set `HF_HUB_OFFLINE=1` once the cache is warm.
- The command prints the exact next command (the explicit migrate step, which
  it never runs itself) plus a review checklist: heading paths, page
  numbers, repeated table headers, dose/contraindication content, chunk
  boundaries, and the OCR-is-disabled note for scanned PDFs.

## Done definition

- Catalog entry reviewed and validated; routing boundary in agreement.
- Source PDF, canonical chunks, and regenerated manifest committed under
  `corpus/` with byte-identical evidence records.
- Runtime validation passes for the full corpus (`make demo-index` +
  `make demo-ready`).
- Eval suite and baseline review completed; blind holdout added and
  leak-checked.
- Wheel/container packaging parity proven.
