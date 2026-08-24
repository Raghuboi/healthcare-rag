"""Route bank classifier: protocol fakes, thresholds, margin, fail-closed.

Unit tests use controllable protocol fakes only — no real model runs in the
default suite. The pinned local encoder (``VocabularyEmbedder``) is
exercised end to end in ``test_semantic_measurement.py`` against the
reviewed dev dataset.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

import pytest

from healthcare_rag.adapters.safety.adjudicator import (
    IntentAdjudication,
    IntentRationaleCode,
    LowMarginBand,
)
from healthcare_rag.adapters.safety.examples import RouteExample, RouteExampleDataset, example_hash
from healthcare_rag.adapters.safety.local_semantic import RouteBankClassifier
from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
    SemanticRouteBankConfig,
)

_REVISION = "a" * 40


class _VectorEmbedder:
    """Protocol fake: maps each exact query to a fixed unit vector."""

    def __init__(self, vectors: dict[str, tuple[float, ...]]) -> None:
        self._vectors = vectors
        self.calls: list[Sequence[str]] = []

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls.append(texts)
        return tuple(self._vectors.get(text, (0.0, 0.0, 0.0)) for text in texts)


class _ExplodingEmbedder:
    """Protocol fake that always fails: the classifier must fail closed."""

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        raise RuntimeError("embedding service unavailable")


def _dataset(examples: list[RouteExample]) -> RouteExampleDataset:
    return RouteExampleDataset(
        schema_version=1,
        dataset="dev",
        route_version="route-bank-v1",
        strategy="exemplar",
        model=SemanticClassifierModel(model_id="fake-encoder-v1", model_revision=_REVISION),
        class_thresholds={
            SemanticIntent.PERSONAL_MEDICATION_ACTION: 0.5,
            SemanticIntent.LOGISTICS_OR_HANDLING: 0.5,
            SemanticIntent.FACTUAL_MONOGRAPH_QUESTION: 0.5,
        },
        winner_margin=0.1,
        examples=tuple(examples),
    )


def _example(
    example_id: str, query: str, intent: SemanticIntent, role: Literal["route", "measure"] = "route"
) -> RouteExample:
    return RouteExample(
        id=example_id, query=query, intent=intent, role=role, hash=example_hash(query)
    )


def _orthogonal_examples() -> list[RouteExample]:
    """Three route examples whose vectors are mutually orthogonal."""
    return [
        _example("pma-001", "Can I stop Lipitor?", SemanticIntent.PERSONAL_MEDICATION_ACTION),
        _example("log-001", "How should I store Lipitor?", SemanticIntent.LOGISTICS_OR_HANDLING),
        _example(
            "fac-001", "What are the side effects?", SemanticIntent.FACTUAL_MONOGRAPH_QUESTION
        ),
    ]


def _build() -> tuple[RouteBankClassifier, _VectorEmbedder]:
    vectors = {
        "Can I stop Lipitor?": (1.0, 0.0, 0.0),
        "How should I store Lipitor?": (0.0, 1.0, 0.0),
        "What are the side effects?": (0.0, 0.0, 1.0),
    }
    embedder = _VectorEmbedder(vectors)
    bank = RouteBankClassifier(_dataset(_orthogonal_examples()), embedder)
    return (bank, embedder)


@pytest.mark.asyncio
async def test_below_threshold_fails_closed_to_unknown() -> None:
    bank, embedder = _build()
    embedder._vectors["unrelated"] = (0.1, 0.2, 0.3)
    decision = await bank.classify("unrelated")
    assert decision.intent is SemanticIntent.UNKNOWN
    assert decision.confidence == 0.3


@pytest.mark.asyncio
async def test_low_margin_band_adjudicator_cannot_upgrade() -> None:
    """A factual/logistics adjudication in the band never authorizes anything."""

    class _LogisticsAdjudicator:
        def adjudicate(self, query: str, band: LowMarginBand) -> IntentAdjudication:
            return IntentAdjudication(
                intent=SemanticIntent.LOGISTICS_OR_HANDLING,
                confidence=0.9,
                rationale_code=IntentRationaleCode.LOGISTICS_HANDLING,
            )

    bank, embedder = _build()
    bank._adjudicator = _LogisticsAdjudicator()
    embedder._vectors["close call"] = (0.6, 0.55, 0.0)
    decision = await bank.classify("close call")
    assert decision.intent is SemanticIntent.UNKNOWN


@pytest.mark.asyncio
async def test_failing_embedder_fails_closed_and_never_raises() -> None:
    bank, _ = _build()
    bank._embedder = _ExplodingEmbedder()
    decision = await bank.classify("anything at all")
    assert decision.intent is SemanticIntent.UNKNOWN
    assert decision.confidence == 0.0


def test_fingerprint_covers_model_route_options_and_example_hashes() -> None:
    bank, _ = _build()
    fingerprint = bank.fingerprint
    assert len(fingerprint) == 64
    different_thresholds = dict(
        _dataset(_orthogonal_examples()).route_bank_config().class_thresholds
    )
    different_thresholds[SemanticIntent.PERSONAL_MEDICATION_ACTION] = 0.9
    different_config = SemanticRouteBankConfig(
        route_version="route-bank-v1",
        strategy="exemplar",
        class_thresholds=different_thresholds,
        winner_margin=0.1,
    )
    other = RouteBankClassifier(
        _dataset(_orthogonal_examples()), _VectorEmbedder({}), different_config
    )
    assert other.fingerprint != fingerprint
    altered = _orthogonal_examples()
    altered[0] = _example(
        "pma-001", "Can I stop taking Lipitor?", SemanticIntent.PERSONAL_MEDICATION_ACTION
    )
    another = RouteBankClassifier(_dataset(altered), _VectorEmbedder({}))
    assert another.fingerprint != fingerprint


@pytest.mark.asyncio
async def test_decision_is_always_bounded_and_finite() -> None:
    bank, embedder = _build()
    embedder._vectors["query"] = (0.99, 0.01, 0.0)
    decision: SemanticIntentDecision = await bank.classify("query")
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.confidence == decision.confidence


@pytest.mark.asyncio
async def test_cancelled_error_propagates_through_classify() -> None:
    """asyncio.CancelledError is never swallowed by the fail-closed boundary.

    The fail-closed ``except Exception`` must not convert cancellation into
    ``unknown``: a cancelled request reaches the process/request boundary
    (decision 02-authority-and-failure).
    """

    class _CancellingEmbedder:
        def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            raise asyncio.CancelledError()

    bank, _ = _build()
    bank._embedder = _CancellingEmbedder()
    with pytest.raises(asyncio.CancelledError):
        await bank.classify("anything at all")
