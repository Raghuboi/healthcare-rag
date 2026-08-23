"""Planned BM25 adapter, planner protocol, and zero-call blocked-service contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import (
    LocalBM25Retriever,
    LocalCorpusIndex,
    PlannedBM25Retriever,
    QueryPlanningMode,
    load_local_corpus,
)
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.query_planning import (
    QueryPlan,
    build_query_plan,
)
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings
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
async def test_kill_switch_none_matches_original_only(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    original = LocalBM25Retriever(index, limit=4)
    planned = _planned(index, mode="none", limit=4)
    for query in _QUERIES:
        baseline = await original.retrieve(query, (Product.LIPITOR,))
        kill_switched = await planned.retrieve(query, (Product.LIPITOR,))
        assert [item.evidence_id for item in baseline] == [
            item.evidence_id for item in kill_switched
        ]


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


def test_route_equality_holds_for_every_frozen_retrieval_case() -> None:
    from evals.models import Suite, load_cases_bytes

    dataset = Path("evals/cases.yaml")
    if not dataset.is_file():
        pytest.skip("frozen eval dataset not present in this checkout")
    cases = [
        case for case in load_cases_bytes(dataset.read_bytes()) if case.suite is Suite.RETRIEVAL
    ]
    assert cases, "frozen retrieval suite must not be empty"
    for case in cases:
        original_route = route_products(case.query)
        plan = build_query_plan(case.query, route=route_products)
        assert plan.original, case.id
        for variant in plan.variants:
            variant_route = route_products(" ".join(variant.tokens))
            assert variant_route.status is original_route.status, case.id
            assert variant_route.products == original_route.products, case.id


@pytest.mark.asyncio
async def test_blocked_service_calls_planner_and_retriever_zero_times(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    recording_planner = _RecordingPlanner()
    retriever = _CountingRetriever(PlannedBM25Retriever(index, limit=4, planner=recording_planner))
    service = RagApplicationService(SafetyPolicy(), retriever, ExtractiveAnswerGenerator())
    outcome = await service.answer(
        UserRequest(
            query="How much Lipitor should I take for my cholesterol?",
            correlation_id="blocked-001",
        )
    )
    assert outcome.disposition.value == "refuse"
    assert recording_planner.calls == 0
    assert retriever.calls == 0


@pytest.mark.asyncio
async def test_default_bootstrap_builds_planned_retriever_and_none_builds_original() -> None:
    # The product default is the semantic profile; this test measures the
    # lexical kill-switch semantics, so the lexical profile is explicit.
    async with ApplicationRuntime(
        Settings(
            generator="extractive",
            retrieval_profile="lexical-baseline-v1",
            semantic_safety_enabled=False,
        )
    ) as runtime:
        assert isinstance(runtime.service._retriever, PlannedBM25Retriever)
    async with ApplicationRuntime(
        Settings(
            generator="extractive",
            retrieval_profile="lexical-baseline-v1",
            semantic_safety_enabled=False,
            query_planning="none",
        )
    ) as runtime:
        assert isinstance(runtime.service._retriever, LocalBM25Retriever)
