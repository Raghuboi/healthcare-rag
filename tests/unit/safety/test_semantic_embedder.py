"""Pinned local encoder and the HTTP embedder (no network in tests)."""

from __future__ import annotations

import json
import math
import urllib.request

import pytest

from healthcare_rag.adapters.safety.local_embedder import (
    ENCODER_DIMENSION,
    LOCAL_ENCODER_REVISION,
    EmbeddingServiceConfig,
    HttpEmbedder,
    VocabularyEmbedder,
)
from healthcare_rag.safety.semantic import SemanticClassifierModel

REVISION_PATTERN = "^[0-9a-f]{40,64}$"


def test_local_encoder_identity_is_pinned_and_immutable() -> None:
    import re

    assert re.match(REVISION_PATTERN, LOCAL_ENCODER_REVISION)
    assert len(LOCAL_ENCODER_REVISION) == 64
    assert VocabularyEmbedder().model_revision == LOCAL_ENCODER_REVISION
    model = SemanticClassifierModel(
        model_id="local-vocabulary-encoder-v1", model_revision=LOCAL_ENCODER_REVISION
    )
    assert model.model_id == "local-vocabulary-encoder-v1"


def test_local_encoder_returns_normalized_fixed_dimension_vectors() -> None:
    embedder = VocabularyEmbedder()
    vectors = embedder.embed(("How should I store Lipitor?", "Can I mash my Lipitor?"))
    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == ENCODER_DIMENSION
        norm = math.sqrt(sum(value * value for value in vector))
        assert norm == pytest.approx(1.0)


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def test_http_embedder_posts_one_batch_and_parses_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        payload = json.loads(request.data.decode("utf-8"))
        calls.append({"url": request.full_url, "texts": payload["texts"], "timeout": timeout})
        return _FakeResponse(json.dumps({"vectors": [[1.0, 0.0], [0.0, 1.0]]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    embedder = HttpEmbedder(
        EmbeddingServiceConfig(url="http://embedder.test/embed", timeout_seconds=2.5)
    )
    vectors = embedder.embed(("a", "b"))
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert calls[0]["url"] == "http://embedder.test/embed"
    assert calls[0]["texts"] == ["a", "b"]
    assert calls[0]["timeout"] == 2.5


def test_http_embedder_rejects_malformed_responses(monkeypatch: pytest.MonkeyPatch) -> None:

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps({"vectors": [[1.0, float("nan")]]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    embedder = HttpEmbedder(EmbeddingServiceConfig(url="http://embedder.test/embed"))
    with pytest.raises(ValueError, match="non-finite"):
        embedder.embed(("a",))

    def wrong_count(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps({"vectors": [[1.0]]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", wrong_count)
    with pytest.raises(ValueError, match="invalid vector batch"):
        embedder.embed(("a", "b"))
