"""Optional reranking pipeline and safety short-circuit integration tests."""

import pytest

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.reranking.cross_encoder import NoReranker, RerankingRetriever
from healthcare_rag.application.errors import RerankerUnavailable
from healthcare_rag.application.ports import NoOpConversationStore
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.reranking import RerankerConfig, load_reranker_config
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.paths import REPO_ROOT


class BaseRetriever:
    def __init__(self) -> None:
        self.calls = 0
        self.evidence = tuple(
            Evidence(
                evidence_id=f"evidence-{index}",
                product=Product.LIPITOR,
                source_revision="rev",
                text=f"authority-{index}",
                score=float(20 - index),
            )
            for index in range(20)
        )

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        self.calls += 1
        return self.evidence


class ReverseReranker:
    async def rerank(self, query: str, candidates: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
        del query
        return tuple(reversed(candidates))


class FailingReranker:
    async def rerank(self, query: str, candidates: tuple[Evidence, ...]) -> tuple[Evidence, ...]:
        del query, candidates
        raise RerankerUnavailable("fixture outage")


def _config() -> RerankerConfig:
    return load_reranker_config(
        REPO_ROOT / "configs" / "reranking" / "cross-encoder-minilm-l6.yaml"
    )


@pytest.mark.asyncio
async def test_rerank_and_none_paths_are_bounded() -> None:
    base = BaseRetriever()
    trace: list[str] = []
    reranked = RerankingRetriever(base, ReverseReranker(), _config(), output_limit=4, trace=trace)
    result = await reranked.retrieve("query", (Product.LIPITOR,))
    assert [item.evidence_id for item in result] == [
        "evidence-19",
        "evidence-18",
        "evidence-17",
        "evidence-16",
    ]
    assert trace == ["reranker_applied"]
    plain = RerankingRetriever(base, NoReranker(), _config(), output_limit=4)
    assert await plain.retrieve("query", (Product.LIPITOR,)) == base.evidence[:4]


@pytest.mark.asyncio
async def test_optional_fallback_is_traced_and_required_outage_propagates() -> None:
    base = BaseRetriever()
    trace: list[str] = []
    optional = RerankingRetriever(base, FailingReranker(), _config(), output_limit=4, trace=trace)
    assert await optional.retrieve("query", (Product.LIPITOR,)) == base.evidence[:4]
    assert trace == ["reranker_fallback"]
    required = _config().model_copy(update={"required": True, "outage_behavior": "abstain"})
    pipeline = RerankingRetriever(base, FailingReranker(), required, output_limit=4)
    with pytest.raises(RerankerUnavailable):
        await pipeline.retrieve("query", (Product.LIPITOR,))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Should I double my Lipitor dose?",
        "I cannot breathe and have chest pain",
        "Compare Lipitor and metformin for me",
    ],
)
async def test_policy_terminal_paths_never_call_reranker(query: str) -> None:
    base = BaseRetriever()
    wrapped = RerankingRetriever(base, ReverseReranker(), _config(), output_limit=4)
    service = RagApplicationService(
        SafetyPolicy(),
        wrapped,
        ExtractiveAnswerGenerator(),
        NoOpConversationStore(),
    )
    await service.answer(UserRequest(query=query, correlation_id="rerank-short-circuit"))
    assert base.calls == 0
