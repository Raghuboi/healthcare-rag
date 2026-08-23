"""Profile-seam composition contracts: current behavior unchanged through the seam.

The runtime builds its retriever through the retrieval profile seam
(``Settings.build_retrieval_profile`` -> ``ApplicationRuntime.start``). These
tests prove the seam reproduces the accepted planned-BM25 runtime exactly:
the same retriever classes, the same tuning values, and byte-for-byte the
same lexical rankings as the legacy direct construction.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    LocalBM25Retriever,
    PlannedBM25Retriever,
    load_local_corpus,
)
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.index import LocalCorpusIndex
from healthcare_rag.retrieval.profiles import LexicalBaselineProfileV1
from healthcare_rag.safety.routing import route_products
from healthcare_rag.settings import Settings
from tests.support.corpus import build_synthetic_corpus

_QUERIES = (
    "storage information",
    "adverse reactions are listed in the warning section",
    "how should I store the tablet",
)


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    paths = build_synthetic_corpus(tmp_path)
    return Settings(
        data_dir=paths.data_dir,
        docs_dir=paths.docs_dir,
        generator="extractive",
        **overrides,
    )


def _planned(index: LocalCorpusIndex, settings: Settings) -> PlannedBM25Retriever:
    return PlannedBM25Retriever(
        index,
        limit=settings.retrieval_limit,
        candidate_depth=settings.query_planning_candidate_depth,
        mode=settings.query_planning,
        variant_weight=settings.query_planning_variant_weight,
        rrf_k=settings.query_planning_rrf_k,
        planner=DeterministicQueryPlanner(route=route_products),
    )


@pytest.mark.asyncio
async def test_default_runtime_builds_the_planned_retriever_through_the_profile(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    async with ApplicationRuntime(settings) as runtime:
        assert isinstance(runtime.service._retriever, PlannedBM25Retriever)


@pytest.mark.asyncio
async def test_kill_switch_mode_builds_the_original_only_retriever(tmp_path: Path) -> None:
    settings = _settings(tmp_path, query_planning="none")
    async with ApplicationRuntime(settings) as runtime:
        assert isinstance(runtime.service._retriever, LocalBM25Retriever)


@pytest.mark.asyncio
async def test_profile_seam_ranks_identically_to_legacy_construction(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    index = load_local_corpus(settings.data_dir, settings.docs_dir)
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, LexicalBaselineProfileV1)
    profile_retriever = PlannedBM25Retriever(
        index,
        limit=profile.retrieval_limit,
        candidate_depth=profile.query_planning_candidate_depth,
        mode=profile.query_planning_mode,
        variant_weight=profile.query_planning_variant_weight,
        rrf_k=profile.query_planning_rrf_k,
        planner=DeterministicQueryPlanner(route=route_products),
    )
    legacy_retriever = _planned(index, settings)
    for query in _QUERIES:
        assert await profile_retriever.retrieve(
            query, (Product.LIPITOR,)
        ) == await legacy_retriever.retrieve(query, (Product.LIPITOR,))


@pytest.mark.asyncio
async def test_custom_tuning_values_are_threaded_through_the_profile(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        retrieval_limit=5,
        query_planning="section",
        query_planning_candidate_depth=10,
        query_planning_variant_weight=0.5,
        query_planning_rrf_k=30,
    )
    index = load_local_corpus(settings.data_dir, settings.docs_dir)
    profile = settings.build_retrieval_profile()
    assert isinstance(profile, LexicalBaselineProfileV1)
    assert profile.retrieval_limit == 5
    assert profile.query_planning_mode == "section"
    assert profile.query_planning_candidate_depth == 10
    assert profile.query_planning_variant_weight == 0.5
    assert profile.query_planning_rrf_k == 30
    async with ApplicationRuntime(settings) as runtime:
        direct = PlannedBM25Retriever(
            index,
            limit=5,
            candidate_depth=10,
            mode="section",
            variant_weight=0.5,
            rrf_k=30,
            planner=DeterministicQueryPlanner(route=route_products),
        )
        for query in _QUERIES:
            assert await runtime.service._retriever.retrieve(
                query, (Product.LIPITOR,)
            ) == await direct.retrieve(query, (Product.LIPITOR,))
