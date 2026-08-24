"""TEI reranking client adapter contract tests."""

from __future__ import annotations

import math

import pytest

from healthcare_rag.adapters.retrieval.reranker_client import (
    TEIRerankClient,
    _parse_rerank_response,
    verify_reranker_identity,
)
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.retrieval.reranking import RerankClient


def test_tei_client_satisfies_the_rerank_client_protocol() -> None:
    assert isinstance(TEIRerankClient("http://reranker:8002"), RerankClient)


def test_parse_rerank_response_reorders_into_input_order() -> None:
    payload = [
        {"index": 2, "score": 0.9},
        {"index": 0, "score": 0.1},
        {"index": 1, "score": 0.5},
    ]
    assert _parse_rerank_response(payload, 3) == (0.1, 0.5, 0.9)


def test_parse_rerank_response_fails_closed_on_corrupt_shapes() -> None:
    with pytest.raises(RetrievalUnavailable, match="shape"):
        _parse_rerank_response([{"index": 0, "score": 0.5}], 2)  # wrong length
    with pytest.raises(RetrievalUnavailable, match="shape"):
        _parse_rerank_response({"not": "a list"}, 2)
    with pytest.raises(RetrievalUnavailable, match="shape"):
        _parse_rerank_response("nope", 2)
    with pytest.raises(RetrievalUnavailable, match="malformed"):
        _parse_rerank_response([0, {"index": 1, "score": 0.4}], 2)
    with pytest.raises(RetrievalUnavailable, match="index"):
        _parse_rerank_response([{"index": 5, "score": 0.5}, {"index": 1, "score": 0.4}], 2)
    with pytest.raises(RetrievalUnavailable, match="duplicate"):
        _parse_rerank_response([{"index": 0, "score": 0.5}, {"index": 0, "score": 0.4}], 2)
    # A repeated index with full length never reaches the "omitted" safety
    # net (duplicate detection fires first); a length mismatch is rejected as
    # a shape error, so the omitted-position check stays defense in depth.
    with pytest.raises(RetrievalUnavailable, match="non-finite"):
        _parse_rerank_response([{"index": 0, "score": math.inf}, {"index": 1, "score": 0.4}], 2)
    with pytest.raises(RetrievalUnavailable, match="non-numeric"):
        _parse_rerank_response([{"index": 0, "score": True}, {"index": 1, "score": 0.4}], 2)


@pytest.mark.asyncio
async def test_client_rerank_posts_payload_and_returns_input_order() -> None:
    client = TEIRerankClient("http://reranker:8002")

    def fake_request(method: str, path: str, payload: object | None) -> object:
        assert method == "POST"
        assert path == "/rerank"
        assert isinstance(payload, dict)
        assert payload["query"] == "storage"
        assert payload["texts"] == ["first", "second", "third"]
        assert payload["top_n"] == 3
        return [
            {"index": 1, "score": 0.9},
            {"index": 0, "score": 0.2},
            {"index": 2, "score": 0.7},
        ]

    client._request = fake_request  # type: ignore[method-assign]
    scores = await client.rerank("storage", ("first", "second", "third"))
    assert scores == (0.2, 0.9, 0.7)


@pytest.mark.asyncio
async def test_client_rerank_empty_input_skips_the_network() -> None:
    client = TEIRerankClient("http://reranker:8002")

    def exploding(_method: str, _path: str, _payload: object | None) -> object:
        raise AssertionError("empty input must not reach the network")

    client._request = exploding  # type: ignore[method-assign]
    assert await client.rerank("storage", ()) == ()


@pytest.mark.asyncio
async def test_client_rerank_propagates_provider_failures() -> None:
    client = TEIRerankClient("http://reranker:8002")

    def failing(_method: str, _path: str, _payload: object | None) -> object:
        raise RetrievalUnavailable("reranking service is unreachable")

    client._request = failing  # type: ignore[method-assign]
    with pytest.raises(RetrievalUnavailable, match="unreachable"):
        await client.rerank("storage", ("first", "second"))


def test_verify_reranker_identity_accepts_the_pin_and_rejects_drift() -> None:
    class _FakeInfoClient(TEIRerankClient):
        def __init__(self, model_id: str, model_sha: str) -> None:
            super().__init__("http://reranker:8002")
            self._model_id = model_id
            self._model_sha = model_sha

        def info(self) -> dict[str, object]:
            return {"model_id": self._model_id, "model_sha": self._model_sha}

    pin_id = "Alibaba-NLP/gte-multilingual-reranker-base"
    pin_sha = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
    observed = verify_reranker_identity(_FakeInfoClient(pin_id, pin_sha), pin_id, pin_sha)
    assert observed == {"model_id": pin_id, "model_sha": pin_sha}
    with pytest.raises(RetrievalUnavailable, match="model"):
        verify_reranker_identity(_FakeInfoClient("other/model", pin_sha), pin_id, pin_sha)
    with pytest.raises(RetrievalUnavailable, match="revision"):
        verify_reranker_identity(_FakeInfoClient(pin_id, "0" * 40), pin_id, pin_sha)
