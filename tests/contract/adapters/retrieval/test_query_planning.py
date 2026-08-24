"""Planned BM25 adapter, planner protocol, and zero-call blocked-service contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import (
    LocalCorpusIndex,
    PlannedBM25Retriever,
    QueryPlanningMode,
    load_local_corpus,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.query_planning import QueryPlan, build_query_plan
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.corpus import build_synthetic_corpus

_QUERIES = (
    "storage information",
    "adverse reactions are listed in the warning section",
    "how should I store the tablet",
    "what are the common adverse reactions",
)


class _RecordingPlanner:
    """QueryPlanner stand-in that counts plan() calls."""

    def __init__(self) -> None:
        self.calls = 0

    def plan(self, query: str) -> QueryPlan:
        self.calls += 1
        return build_query_plan(query)


class _CountingRetriever:
    """Retriever wrapper that counts retrieve() calls."""

    def __init__(self, inner: PlannedBM25Retriever) -> None:
        self._inner = inner
        self.calls = 0

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        self.calls += 1
        return await self._inner.retrieve(query, products)


def _planned(
    index: LocalCorpusIndex, *, mode: QueryPlanningMode = "full", limit: int = 4
) -> PlannedBM25Retriever:
    return PlannedBM25Retriever(index, limit=limit, mode=mode)


@pytest.mark.asyncio
async def test_planned_retriever_returns_canonical_bounded_evidence(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    retriever = _planned(index, limit=4)
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence
    assert len(evidence) <= 4
    ids = [item.evidence_id for item in evidence]
    assert len(ids) == len(set(ids))
    for item in evidence:
        canonical = index.evidence(item.evidence_id)
        assert canonical is not None
        assert item.text == canonical.text
        assert item.product is canonical.product
        assert item.source_revision == canonical.source_revision


@pytest.mark.asyncio
async def test_full_mode_never_duplicates_and_is_deterministic(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    retriever = _planned(index, mode="full", limit=4)
    for query in _QUERIES:
        first = await retriever.retrieve(query, (Product.LIPITOR,))
        second = await retriever.retrieve(query, (Product.LIPITOR,))
        assert [item.evidence_id for item in first] == [item.evidence_id for item in second]
        assert len({item.evidence_id for item in first}) == len(first)


@pytest.mark.asyncio
async def test_blocked_service_calls_planner_and_retriever_zero_times(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    recording_planner = _RecordingPlanner()
    retriever = _CountingRetriever(PlannedBM25Retriever(index, limit=4, planner=recording_planner))
    service = RagApplicationService(SafetyPolicy(), retriever, ExtractiveAnswerGenerator())
    outcome = await service.answer(
        UserRequest(
            query="How much Lipitor should I take for my cholesterol?", correlation_id="blocked-001"
        )
    )
    assert outcome.disposition.value == "refuse"
    assert recording_planner.calls == 0
    assert retriever.calls == 0
