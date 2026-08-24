"""Opt-in proof of the reviewer-facing live Weaviate BM25 path."""

from __future__ import annotations

import os

import pytest

from healthcare_rag.adapters.retrieval.weaviate import WeaviateBM25Retriever, build_gateway
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.weaviate_index import WeaviateIndexConfig, load_corpus
from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVIATE_LIVE_TESTS") != "1",
    reason="requires the live Weaviate stack (set WEAVIATE_LIVE_TESTS=1)",
)

CONFIG = WeaviateIndexConfig()
DATA_DIR = REPO_ROOT / "data"
DOCS_DIR = DATA_DIR / "monographs"
_, RECORDS = load_corpus(DATA_DIR, DOCS_DIR)
EXPECTED_TOTAL = len(RECORDS)


@pytest.mark.asyncio
async def test_live_bm25_query_through_adapter() -> None:
    retriever = WeaviateBM25Retriever(
        config=CONFIG,
        retrieval_limit=4,
        candidate_depth=20,
        gateway=build_gateway(CONFIG),
        expected_object_count=EXPECTED_TOTAL,
    )
    try:
        retriever.open()
        hits = await retriever.search_bm25(
            "At what temperature is atorvastatin kept?", (Product.LIPITOR,)
        )
        assert hits
        assert all(hit.product is Product.LIPITOR for hit in hits)
        assert all(hit.evidence_id and hit.page_numbers for hit in hits)
        metformin = await retriever.search_bm25(
            "How should metformin be stored?", (Product.METFORMIN,)
        )
        assert metformin
        assert all(hit.product is Product.METFORMIN for hit in metformin)
    finally:
        retriever.close()
