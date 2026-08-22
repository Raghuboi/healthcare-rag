"""Immutable BM25 retriever adapter over the startup-built corpus index."""

from __future__ import annotations

from pathlib import Path

from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.ingestion.manifest import (
    ManifestError,
    load_manifest,
    validate_corpus,
)
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.lexical import rank


class LocalBM25Retriever:
    """Retrieve over a prebuilt immutable index; performs zero corpus file I/O.

    The index is built once at startup (see :func:`load_local_corpus`) and
    injected; each request only tokenizes the query and scores in memory.
    """

    def __init__(self, index: LocalCorpusIndex, limit: int = 4) -> None:
        self._index = index
        self._limit = limit

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Rank the immutable startup index without corpus file I/O or mutation."""
        return rank(tokenize(query), self._index, products, self._limit)


def load_local_corpus(data_dir: Path, docs_dir: Path) -> LocalCorpusIndex:
    """Build the immutable corpus index once at startup.

    Missing, stale, malformed, or legacy-format corpus data raises the typed
    operational :class:`CorpusUnavailable` with the original cause preserved.
    """
    try:
        manifest = load_manifest(data_dir / "manifest.json")
        records = validate_corpus(manifest, data_dir, docs_dir)
        return LocalCorpusIndex.from_records(records, manifest)
    except ManifestError as error:
        raise CorpusUnavailable("local corpus is missing, stale, or invalid") from (
            error.__cause__ if error.__cause__ is not None else error
        )
    except OSError as error:
        raise CorpusUnavailable("local corpus is missing, stale, or invalid") from error
