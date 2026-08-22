"""Explicit operator command to convert legacy chunk JSON to canonical form.

The command writes three deterministic artifacts: the canonical chunk
envelope, the old-to-new evidence ID migration map, and a regenerated corpus
manifest. It refuses to overwrite existing outputs without ``--force``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import ManifestError
from healthcare_rag.ingestion.migration import migrate


def main() -> None:
    """Parse migration arguments and execute one atomic canonical conversion."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a legacy chunk JSON array into the canonical envelope, an "
            "old-to-new evidence ID map, and a regenerated corpus manifest."
        )
    )
    parser.add_argument("input", type=Path, help="legacy chunk JSON array")
    parser.add_argument("source", type=Path, help="source monograph PDF")
    parser.add_argument("output", type=Path, help="canonical chunk envelope output")
    parser.add_argument("--product", type=Product, required=True, help="product value")
    parser.add_argument(
        "--map-output",
        type=Path,
        help="migration map output (default: output parent/migration-map.json)",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="corpus manifest output (default: output parent/manifest.json)",
    )
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    parser.add_argument("--chunk-target", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    map_path = (
        args.map_output
        if args.map_output is not None
        else args.output.parent / "migration-map.json"
    )
    manifest_path = (
        args.manifest_output
        if args.manifest_output is not None
        else args.output.parent / "manifest.json"
    )
    try:
        result = migrate(
            args.input,
            args.source,
            args.output,
            args.product,
            map_path=map_path,
            manifest_path=manifest_path,
            force=args.force,
            chunk_target=args.chunk_target,
            chunk_overlap=args.chunk_overlap,
        )
    except (FileExistsError, OSError, ValueError, ManifestError) as error:
        # Typed corpus/manifest failures exit nonzero with a content-free
        # message and no traceback or raw payload at the process boundary.
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"wrote {result.chunk_count} canonical chunks and {result.map_count} "
        f"migration entries to {result.output_path}"
    )


if __name__ == "__main__":
    main()
