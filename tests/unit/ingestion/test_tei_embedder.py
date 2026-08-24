"""TEIEmbedder wire-contract unit tests (hermetic, no network)."""

from __future__ import annotations

import pytest

from healthcare_rag.ingestion.weaviate_index import (
    TEIEmbedder,
    WeaviateIndexConfig,
)


class _EmptyBodyResponse:
    """Minimal ``urlopen`` response with an empty 200 body (TEI /health)."""

    def __enter__(self) -> _EmptyBodyResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return b""


def test_health_accepts_tei_empty_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """TEI 1.9.3 /health answers 200 with an empty body; that is a healthy signal."""

    def _fake_urlopen(_request: object, timeout: float = 0.0) -> _EmptyBodyResponse:
        del _request, timeout
        return _EmptyBodyResponse()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    assert TEIEmbedder("http://127.0.0.1:8001").health() == {}


def test_weaviate_index_config_accepts_unset_embedding_endpoint() -> None:
    """None embedding_base_url means not configured; defaults stay loopback."""
    assert WeaviateIndexConfig().embedding_base_url == "http://127.0.0.1:8001"
    assert WeaviateIndexConfig(embedding_base_url=None).embedding_base_url is None
