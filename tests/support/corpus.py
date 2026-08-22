"""Shared synthetic-corpus helpers for Plan 006 corpus/retrieval tests.

``build_synthetic_corpus`` migrates synthetic legacy rows through the real
migration pipeline (``healthcare_rag.ingestion.migration``), so tests exercise
the same deterministic conversion the operator runs. Every synthetic corpus
contains BOTH supported products because runtime validation rejects a manifest
that does not cover every supported product. All content is synthetic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.migration import migrate

SYNTHETIC_ROWS = [
    {
        "text": "Storage information for the synthetic monograph.",
        "contextualized": "Storage information for the synthetic monograph.",
        "page_numbers": [3],
    },
    {
        "text": "Adverse reactions are listed in the warning section.",
        "contextualized": "Adverse reactions are listed in the warning section.",
        "page_numbers": [5],
    },
]


@dataclass(frozen=True)
class CorpusPaths:
    """Paths of a freshly migrated synthetic corpus."""

    data_dir: Path
    docs_dir: Path
    manifest_path: Path
    map_path: Path


def build_synthetic_corpus(
    tmp_path: Path,
    product: Product = Product.LIPITOR,
    rows: list[dict[str, object]] | None = None,
    source_bytes: bytes = b"synthetic-source-pdf-bytes",
    force: bool = False,
) -> CorpusPaths:
    """Migrate synthetic legacy rows into a canonical corpus inside tmp_path.

    Both products are always migrated so the regenerated manifest covers every
    supported product (validation rejects incomplete manifests). ``product``
    selects which product's migration map is returned as ``map_path``; the
    per-product maps follow the tracked data layout (migration-map-<product>).
    """
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    data_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    for index, prod in enumerate((Product.LIPITOR, Product.METFORMIN)):
        source = docs_dir / f"{prod.value}.pdf"
        source.write_bytes(source_bytes)
        legacy = tmp_path / f"legacy_{prod.value}.json"
        legacy.write_text(json.dumps(rows if rows is not None else SYNTHETIC_ROWS))
        output = data_dir / f"chunks_{prod.value}.json"
        map_path = data_dir / f"migration-map-{prod.value}.json"
        migrate(
            legacy,
            source,
            output,
            prod,
            map_path=map_path,
            manifest_path=manifest_path,
            force=force or index > 0,
        )
    return CorpusPaths(
        data_dir, docs_dir, manifest_path, data_dir / f"migration-map-{product.value}.json"
    )
