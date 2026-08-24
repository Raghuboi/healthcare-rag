"""TEI reranking client adapter contract tests."""

from __future__ import annotations

import pytest

from healthcare_rag.adapters.retrieval.reranker_client import (
    TEIRerankClient,
    _parse_rerank_response,
    verify_reranker_identity,
)
from healthcare_rag.application.errors import RetrievalUnavailable


def test_parse_rerank_response_reorders_into_input_order() -> None:
    payload = [{"index": 2, "score": 0.9}, {"index": 0, "score": 0.1}, {"index": 1, "score": 0.5}]
    assert _parse_rerank_response(payload, 3) == (0.1, 0.5, 0.9)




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
