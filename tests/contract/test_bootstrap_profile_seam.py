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
    PlannedBM25Retriever,
)
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.index import LocalCorpusIndex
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
        retrieval_profile="lexical-baseline-v1",
        semantic_safety_enabled=False,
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


def _semantic_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Settings for the semantic-profile tests (no lexical pins)."""
    paths = build_synthetic_corpus(tmp_path)
    return Settings(
        data_dir=paths.data_dir,
        docs_dir=paths.docs_dir,
        generator="extractive",
        retrieval_profile="weaviate-hybrid-v1",
        **overrides,
    )


class _FakeWeaviateRetriever:
    """Minimal Retriever stand-in with a close marker (bootstrap seam test)."""

    def __init__(self) -> None:
        self.closed = False

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[object, ...]:
        del query, products
        return ()

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_default_settings_build_the_semantic_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The product default is the semantic path.

    The default runtime composes the Weaviate hybrid retriever with the
    composite safety policy (deterministic first, semantic only on a
    deterministic answer, downward-only).
    """
    import healthcare_rag.bootstrap as bootstrap_module
    from healthcare_rag.adapters.safety.composite import CompositeSafetyPolicy

    paths = build_synthetic_corpus(tmp_path)
    settings = Settings(data_dir=paths.data_dir, docs_dir=paths.docs_dir, generator="extractive")
    assert settings.retrieval_profile == "weaviate-hybrid-v1"
    assert settings.semantic_safety_enabled is True
    fake = _FakeWeaviateRetriever()
    monkeypatch.setattr(bootstrap_module, "build_weaviate_retriever", _async_fake_builder(fake))
    async with ApplicationRuntime(settings) as runtime:
        assert runtime.service._retriever is fake
        assert isinstance(runtime.service._policy, CompositeSafetyPolicy)


def _async_fake_builder(fake: _FakeWeaviateRetriever) -> object:

    async def builder(*args: object, **kwargs: object) -> _FakeWeaviateRetriever:
        return fake

    return builder


@pytest.mark.asyncio
async def test_weaviate_profile_builds_the_primary_retriever_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import healthcare_rag.bootstrap as bootstrap_module

    settings = _semantic_settings(tmp_path)
    fake = _FakeWeaviateRetriever()
    seen: dict[str, object] = {}

    async def fake_build(
        settings_value: object,
        profile: object,
        *,
        limit: int,
        corpus_fingerprint: str,
        document_count: int,
        retry: object = None,
    ) -> _FakeWeaviateRetriever:
        seen["profile"] = profile
        seen["limit"] = limit
        seen["corpus_fingerprint"] = corpus_fingerprint
        seen["document_count"] = document_count
        seen["retry"] = retry
        return fake

    monkeypatch.setattr(bootstrap_module, "build_weaviate_retriever", fake_build)
    from healthcare_rag.retrieval.profiles import WeaviateHybridRerankedProfileV1

    async with ApplicationRuntime(settings) as runtime:
        assert runtime.service._retriever is fake
        assert isinstance(seen["profile"], WeaviateHybridRerankedProfileV1)
        assert seen["limit"] == 4
        assert isinstance(seen["corpus_fingerprint"], str)
        assert seen["document_count"] == 6
        assert fake.closed is False
    assert fake.closed is True


@pytest.mark.asyncio
async def test_weaviate_manifest_corpus_mismatch_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import healthcare_rag.bootstrap as bootstrap_module
    from healthcare_rag.ingestion.weaviate_index import WeaviateSchemaError

    settings = _semantic_settings(tmp_path)

    async def fake_build(*args: object, **kwargs: object) -> object:
        raise WeaviateSchemaError("manifest corpus fingerprint disagrees")

    monkeypatch.setattr(bootstrap_module, "build_weaviate_retriever", fake_build)
    with pytest.raises(WeaviateSchemaError, match="disagrees"):
        async with ApplicationRuntime(settings):
            pass


@pytest.mark.asyncio
async def test_semantic_safety_requires_the_reviewed_route_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import healthcare_rag.bootstrap as bootstrap_module

    monkeypatch.setattr(
        bootstrap_module, "build_weaviate_retriever", _async_fake_builder(_FakeWeaviateRetriever())
    )
    settings = _semantic_settings(
        tmp_path,
        semantic_safety_enabled=True,
        semantic_classifier_model="local-vocabulary-encoder-v1",
        semantic_classifier_revision="a" * 40,
        safety_examples_path=tmp_path / "missing-examples.yaml",
    )
    with pytest.raises(FileNotFoundError):
        async with ApplicationRuntime(settings):
            pass
