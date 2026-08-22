"""Lazy CrossEncoder contract tests; real model requires explicit opt-in."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import ClassVar

import pytest

import healthcare_rag.adapters.reranking.cross_encoder as adapter_module
from healthcare_rag.adapters.reranking.cross_encoder import CrossEncoderReranker
from healthcare_rag.application.errors import RerankerUnavailable
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.reranking import RerankerConfig, load_reranker_config
from tests.support.paths import REPO_ROOT


class Values:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


class FakeCrossEncoder:
    constructor: ClassVar[dict[str, object]] = {}
    pairs: ClassVar[list[tuple[str, str]]] = []

    def __init__(self, model_id: str, **kwargs: object) -> None:
        type(self).constructor = {"model_id": model_id, **kwargs}
        self.model = SimpleNamespace(get_memory_footprint=lambda: 1234)

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> Values:
        del kwargs
        type(self).pairs = pairs
        return Values([float(index) for index in range(len(pairs))])


def _config() -> RerankerConfig:
    return load_reranker_config(
        REPO_ROOT / "configs" / "reranking" / "cross-encoder-minilm-l6.yaml"
    )


def _evidence(index: int) -> Evidence:
    return Evidence(
        evidence_id=f"evidence-{index}",
        product=Product.LIPITOR,
        source_revision="rev",
        text=f"authority-{index}",
        score=0,
    )


@pytest.mark.asyncio
async def test_adapter_batches_pairs_and_preserves_all_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    def modules(name: str):
        if name == "sentence_transformers":
            return SimpleNamespace(CrossEncoder=FakeCrossEncoder)
        if name == "huggingface_hub":
            return SimpleNamespace(try_to_load_from_cache=lambda *args, **kwargs: None)
        raise ImportError(name)

    monkeypatch.setattr(adapter_module, "import_module", modules)
    reranker = CrossEncoderReranker(_config())
    candidates = tuple(_evidence(index) for index in range(15))
    result = await reranker.rerank("query", candidates)
    assert len(FakeCrossEncoder.pairs) == 12
    assert {item.evidence_id for item in result} == {item.evidence_id for item in candidates}
    assert result[-3:] == candidates[-3:]
    assert FakeCrossEncoder.constructor["revision"] == _config().model_revision
    assert FakeCrossEncoder.constructor["max_length"] == 512
    assert reranker.model_memory_bytes == 1234
    assert reranker.last_inference_milliseconds is not None


def test_unprepared_model_maps_to_typed_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str):
        raise ImportError(name)

    monkeypatch.setattr(adapter_module, "import_module", missing)
    with pytest.raises(RerankerUnavailable, match="unavailable"):
        CrossEncoderReranker(_config())


@pytest.mark.skipif(
    os.environ.get("RUN_RERANKER_INTEGRATION") != "1",
    reason="explicit opt-in: downloads/loads pinned local CrossEncoder",
)
@pytest.mark.asyncio
async def test_real_cross_encoder_scores_bounded_fixture() -> None:
    reranker = CrossEncoderReranker(_config())
    candidates = tuple(_evidence(index) for index in range(4))
    result = await reranker.rerank("Lipitor contraindications", candidates)
    assert {item.evidence_id for item in result} == {item.evidence_id for item in candidates}
    assert all(0 <= item.score <= 1 for item in result)
    assert reranker.model_memory_bytes is not None
    assert reranker.model_artifact_bytes is not None
