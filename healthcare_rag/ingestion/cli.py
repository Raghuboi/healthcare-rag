"""Migrate legacy chunk JSON to versioned provenance records."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter

from healthcare_rag.domain.models import Product
from healthcare_rag.ingestion.schema import (
    ChunkRecord,
    convert_legacy_chunks,
    make_index_fingerprint,
)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(content)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def migrate(
    input_path: Path,
    source_path: Path,
    output_path: Path,
    product: Product,
    embedding_model: str,
    chunk_target: int,
    chunk_overlap: int,
) -> int:
    payload = json.loads(input_path.read_text())
    if not isinstance(payload, list):
        raise ValueError("chunk input must be a JSON array")
    rows = cast(list[dict[str, Any]], payload)
    records = convert_legacy_chunks(rows, source_path, product, embedding_model)
    fingerprint = make_index_fingerprint(embedding_model, chunk_target, chunk_overlap)
    envelope = {
        "index_fingerprint": fingerprint.model_dump(mode="json"),
        "chunks": TypeAdapter(tuple[ChunkRecord, ...]).dump_python(records, mode="json"),
    }
    _atomic_write(output_path, json.dumps(envelope, indent=2, sort_keys=True) + "\n")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--product", type=Product, required=True)
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--chunk-target", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    count = migrate(
        args.input,
        args.source,
        args.output,
        args.product,
        args.embedding_model,
        args.chunk_target,
        args.chunk_overlap,
    )
    print(f"wrote {count} deterministic chunks to {args.output}")


if __name__ == "__main__":
    main()
