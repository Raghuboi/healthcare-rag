from __future__ import annotations

import asyncio
import math
from collections import Counter
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError

from healthcare_rag.application.errors import RetrievalUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.ingestion import tokenize
from healthcare_rag.retrieval import ranking, rewriting
from healthcare_rag.retrieval.candidates import CandidateHit
from healthcare_rag.retrieval.embedding import TEIEmbedder
from healthcare_rag.retrieval.index import LocalCorpusIndex, load_local_corpus
from healthcare_rag.retrieval.indexing import WeaviateUnavailableError
from healthcare_rag.retrieval.lexical import PlannedBM25Retriever, bm25_score, rank
from healthcare_rag.retrieval.models import ProductStats, TokenizedDocument
from healthcare_rag.retrieval.weaviate import _retry_transient
from tests.fixtures import FakeRetriever, build_synthetic_corpus


def _hit(**overrides: object) -> CandidateHit:
    values: dict[str, object] = {
        "evidence_id": "evidence-0001",
        "source": "sparse",
        "source_rank": 1,
        "raw_score": 3.5,
        "normalized_score": 0.7,
    }
    values.update(overrides)
    return CandidateHit(**values)


def _evidence(evidence_id: str, **overrides: object) -> Evidence:
    values: dict[str, object] = {
        "product": Product.LIPITOR,
        "source_revision": "r" * 16,
        "text": "Synthetic monograph text.",
        "score": 0.0,
    }
    values.update(overrides)
    return Evidence(evidence_id=evidence_id, **values)


def _score(evidence_id: str, rank: int, raw: float) -> ranking.RerankScore:
    return ranking.RerankScore(evidence_id=evidence_id, source_rank=rank, raw_score=raw)


class _FakeRerankClient:
    def __init__(self, scores: tuple[float, ...] | None = None) -> None:
        self.scores = scores

    async def rerank(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        if self.scores is None:
            raise RetrievalUnavailableError("injected reranker failure")
        return self.scores


def _stage(items, scores, *, blend_weight=0.6):
    return ranking.RerankStage(
        FakeRetriever(evidence=items),
        _FakeRerankClient(scores),
        rerank_depth=8,
        final_depth=4,
        blend_weight=blend_weight,
    )


def _document(chunk_id: str, tokens: tuple[str, ...]) -> TokenizedDocument:
    text = " ".join(tokens)
    return TokenizedDocument(
        chunk_id, Product.LIPITOR, tokens, text, text, (1,), "r" * 16, len(tokens)
    )


def _stats(documents: tuple[TokenizedDocument, ...]) -> ProductStats:
    return ProductStats(
        Product.LIPITOR,
        documents,
        Counter(token for document in documents for token in set(document.tokens)),
        len(documents),
        sum(len(d.tokens) for d in documents) / max(len(documents), 1),
    )


class _Exploding:
    def __init__(self, failures: int, error: Exception, result: str = "ok") -> None:
        self.failures, self.error, self.result, self.calls = failures, error, result, 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return self.result


def test_candidate_validation_and_diversity_deduplication() -> None:
    with pytest.raises(ValidationError):
        _hit(raw_score=math.nan)
    hit = _hit()
    with pytest.raises(ValidationError):
        hit.evidence_id = "evidence-0002"
    same = "Store at room temperature."
    candidates = (
        _evidence("evidence-0001", text=same),
        _evidence("evidence-0002", text=same),
        _evidence("evidence-0003", text="A different sentence."),
    )
    selected = ranking.select_diverse(candidates, final_depth=3, preserve_top_n=0)
    assert [item.evidence_id for item in selected] == ["evidence-0001", "evidence-0003"]


def test_rrf_matches_hand_calculation_and_weights() -> None:
    first = (_evidence("aaa-0000001"), _evidence("bbb-0000002"))
    second = (_evidence("bbb-0000002"), _evidence("ccc-0000003"))
    for weights, expected, top_score in (
        ((1.0, 0.25), ["bbb-0000002", "aaa-0000001", "ccc-0000003"], 1 / 62 + 0.25 / 61),
        ((0.25, 1.0), ["bbb-0000002", "ccc-0000003", "aaa-0000001"], 0.25 / 62 + 1 / 61),
    ):
        result = ranking.reciprocal_rank_fusion(
            (first, second), rrf_k=60, weights=weights, candidate_depth=2
        )
        assert [item.evidence_id for item in result] == expected
        assert result[0].score == pytest.approx(top_score)
    with pytest.raises(ValueError, match="duplicate"):
        ranking.reciprocal_rank_fusion(
            ((first[0], first[0]),), rrf_k=60, weights=(1.0,), candidate_depth=2
        )


@pytest.mark.asyncio
async def test_planned_retriever_returns_canonical_bounded_evidence(tmp_path: Path) -> None:
    paths = build_synthetic_corpus(tmp_path)
    index = load_local_corpus(paths.data_dir, paths.docs_dir)
    evidence = await PlannedBM25Retriever(index, limit=4).retrieve("storage", (Product.LIPITOR,))
    assert evidence and len(evidence) <= 4
    assert len({item.evidence_id for item in evidence}) == len(evidence)
    for item in evidence:
        canonical = index.evidence(item.evidence_id)
        assert canonical is not None and (item.text, item.product, item.source_revision) == (
            canonical.text,
            canonical.product,
            canonical.source_revision,
        )


_REPRESENTATIVE_QUERIES = (
    "how should I store my Lipitor doses",
    "does Lipitor interact with other drugs",
    "what happens if I miss a dose",
    "what adverse reactions are listed for Lipitor",
    "can metformin be taken with alcohol",
    "what is the recommended dosage",
)


def test_plan_variants_bounded_token_safe_and_fingerprint_pinned() -> None:
    assert isinstance(rewriting.PLANNER_VERSION, str) and rewriting.PLANNER_VERSION
    first = rewriting.planner_sha256()
    assert first == rewriting.planner_sha256() and len(first) == 64
    assert all(character in "0123456789abcdef" for character in first)
    query = "what forms of Lipitor are available and how should it be stored"
    unguarded = rewriting.build_query_plan(query)
    assert any("formulation" in variant.tokens for variant in unguarded.variants)
    guarded = rewriting.build_query_plan(query, route=lambda q: "x" if "formulation" in q else "y")
    assert guarded.variants
    assert all("formulation" not in variant.tokens for variant in guarded.variants)
    for query in _REPRESENTATIVE_QUERIES:
        plan = rewriting.build_query_plan(query)
        assert plan.original == tokenize(query) and plan.original
        assert len(plan.variants) <= rewriting.MAX_VARIANTS
        assert 1 <= 1 + len(plan.variants) <= 4
        for variant in plan.variants:
            assert len(variant.tokens) <= rewriting.MAX_VARIANT_TOKENS
            assert Counter(plan.original) <= Counter(variant.tokens)


def test_reranker_client_parses_scores_and_verifies_identity() -> None:
    payload = [{"index": 2, "score": 0.9}, {"index": 0, "score": 0.1}, {"index": 1, "score": 0.5}]
    assert ranking._parse_rerank_response(payload, 3) == (0.1, 0.5, 0.9)
    client = mock.create_autospec(ranking.HttpRerankClient)
    pin_id = "Alibaba-NLP/gte-multilingual-reranker-base"
    pin_sha = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
    client.info.return_value = {"model_id": pin_id, "model_sha": pin_sha}
    observed = ranking.verify_reranker_identity(client, pin_id, pin_sha)
    assert observed == {"model_id": pin_id, "model_sha": pin_sha}
    for info, match in (
        ({"model_id": "other/model", "model_sha": pin_sha}, "model"),
        ({"model_id": pin_id, "model_sha": "0" * 40}, "revision"),
    ):
        client.info.return_value = info
        with pytest.raises(RetrievalUnavailableError, match=match):
            ranking.verify_reranker_identity(client, pin_id, pin_sha)


@pytest.mark.asyncio
async def test_rerank_application_and_stage_contracts() -> None:
    candidates = tuple(_evidence(f"evidence-000{i}") for i in range(1, 4))
    scores = (_score("evidence-0001", 1, 0.1), _score("evidence-0002", 2, 5.0))
    output = ranking.apply_rerank_scores(candidates, scores, rerank_depth=2)
    assert [i.evidence_id for i in output] == ["evidence-0002", "evidence-0001", "evidence-0003"]
    assert output[0].score > output[1].score and 0 < output[0].score <= 1
    for scores in (
        (_score("evidence-0001", 1, 1.0), _score("evidence-9999", 2, 2.0)),
        (_score("evidence-0001", 1, 1.0),),
    ):
        with pytest.raises(ValueError, match="introduced or dropped"):
            ranking.apply_rerank_scores(candidates, scores, rerank_depth=2)
    for rerank, ranks, weight, expected in (
        ((0.0, 1.0), (1, 2), 0.5, (0.5, 0.75)),
        ((1.0, 0.0), (1, 2), 0.0, (1.0, 0.5)),
        ((0.0, 1.0), (1, 2), 1.0, (0.0, 1.0)),
    ):
        assert ranking.blend_rerank_scores(
            normalized_rerank=rerank, source_rank=ranks, blend_weight=weight, depth=2
        ) == pytest.approx(expected)
    items = (
        _evidence("evidence-0001", text="Storage at room temperature is recommended."),
        *(
            _evidence(f"evidence-000{i}", text=f"Unrelated statement {label}.")
            for i, label in enumerate(("two", "three", "four", "five"), start=2)
        ),
    )
    stage = _stage(items, (0.0, 1.0, 0.9, 0.8, 0.7), blend_weight=1.0)
    output = await stage.retrieve("storage room temperature", (Product.LIPITOR,))
    ids = [item.evidence_id for item in output]
    assert "evidence-0001" in ids and ids.index("evidence-0001") < 4
    stage = _stage(tuple(_evidence(f"evidence-000{i}") for i in range(1, 4)), None)
    with pytest.raises(RetrievalUnavailableError):
        await stage.retrieve("storage", (Product.LIPITOR,))
    assert (t := stage.rerank_observation()) is not None and t[0] is not None and t[0] == t[1]


def test_flashrank_readiness_requires_complete_cached_model(tmp_path) -> None:
    model = "tiny-reranker"
    assert not ranking.flashrank_ready(model, str(tmp_path))
    model_dir = tmp_path / model
    model_dir.mkdir()
    for name in ("config.json", "tokenizer.json", "model.onnx"):
        (model_dir / name).write_text("x")
    assert ranking.flashrank_ready(model, str(tmp_path)) == ranking.flashrank_available()


def test_bm25_idf_formula_and_rank_order() -> None:
    single = (_document("a" * 24, ("storage",)),)
    every = (
        _document("a" * 24, ("storage", "information")),
        _document("b" * 24, ("storage", "monograph")),
    )
    for documents, expected in ((single, math.log(4 / 3)), (every, math.log(1.2))):
        stats = _stats(documents)
        score = bm25_score(
            ("storage",),
            documents[0].tokens,
            stats.document_frequency,
            stats.total_documents,
            stats.average_document_length,
        )
        assert score == pytest.approx(expected)
    documents = (
        _document("a" * 24, ("storage", "storage", "x", "y")),
        _document("b" * 24, ("storage",)),
    )
    index = LocalCorpusIndex(
        documents=documents,
        product_stats={Product.LIPITOR: _stats(documents)},
        evidence_by_id={d.chunk_id: _evidence(d.chunk_id, text=d.text) for d in documents},
        corpus_fingerprint="c" * 64,
        index_fingerprint="i" * 64,
    )
    ranked = rank(("storage",), index, (Product.LIPITOR,), limit=10)
    assert [item.evidence_id for item in ranked] == ["b" * 24, "a" * 24]


@pytest.mark.asyncio
async def test_transient_failure_is_retried_with_jitter_until_success(monkeypatch) -> None:
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _captured_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _captured_sleep)
    operation = _Exploding(2, WeaviateUnavailableError("transient"))
    result = await _retry_transient(3, 0.01, 0.05, operation, transient=WeaviateUnavailableError)
    assert result == "ok" and operation.calls == 3 and len(sleeps) == 2
    assert all(0.0 <= delay <= cap for delay, cap in zip(sleeps, (0.01, 0.02), strict=True))


def test_health_accepts_tei_empty_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", mock.mock_open(read_data=b""))
    assert TEIEmbedder("http://127.0.0.1:8001").health() == {}
