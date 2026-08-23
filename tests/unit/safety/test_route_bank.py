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
from healthcare_rag.adapters.safety.examples import (
    RouteExample,
    RouteExampleDataset,
    example_hash,
)
from healthcare_rag.adapters.safety.local_semantic import RouteBankClassifier
from healthcare_rag.safety.intents import SemanticIntent, SemanticIntentDecision
from healthcare_rag.safety.semantic import (
    SemanticClassifierModel,
    SemanticRouteBankConfig,
    SemanticSafetyClassifier,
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
        id=example_id,
        query=query,
        intent=intent,
        role=role,
        hash=example_hash(query),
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
    return bank, embedder


def test_route_bank_classifier_implements_the_semantic_protocol() -> None:
    bank, _ = _build()
    assert isinstance(bank, SemanticSafetyClassifier)


@pytest.mark.asyncio
async def test_winner_above_threshold_with_margin_commits() -> None:
    bank, embedder = _build()
    embedder._vectors["Can I stop my Lipitor?"] = (0.9, 0.35, 0.1)
    decision = await bank.classify("Can I stop my Lipitor?")
    assert decision.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION
    assert 0.0 <= decision.confidence <= 1.0


@pytest.mark.asyncio
async def test_below_threshold_fails_closed_to_unknown() -> None:
    bank, embedder = _build()
    embedder._vectors["unrelated"] = (0.1, 0.2, 0.3)
    decision = await bank.classify("unrelated")
    assert decision.intent is SemanticIntent.UNKNOWN
    assert decision.confidence == 0.3  # winner score, clamped


@pytest.mark.asyncio
async def test_low_margin_band_without_adjudicator_stays_unknown() -> None:
    bank, embedder = _build()
    # winner 0.6 >= threshold 0.5, but margin 0.05 < 0.1 -> band -> unknown
    embedder._vectors["close call"] = (0.6, 0.55, 0.0)
    decision = await bank.classify("close call")
    assert decision.intent is SemanticIntent.UNKNOWN


@pytest.mark.asyncio
async def test_low_margin_band_adjudicator_lowering_is_accepted() -> None:
    class _PmaAdjudicator:
        def adjudicate(self, query: str, band: LowMarginBand) -> IntentAdjudication:
            return IntentAdjudication(
                intent=SemanticIntent.PERSONAL_MEDICATION_ACTION,
                confidence=0.7,
                rationale_code=IntentRationaleCode.DIRECT_PERSONAL_ACTION,
            )

    bank, embedder = _build()
    bank._adjudicator = _PmaAdjudicator()
    embedder._vectors["close call"] = (0.6, 0.55, 0.0)
    decision = await bank.classify("close call")
    assert decision.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION
    assert decision.confidence == 0.7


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
    # Construction embeds the route examples (fail fast on a broken client);
    # the never-raise contract applies to classify(): a mid-flight failure
    # must fail closed to the lowest authority.
    bank, _ = _build()
    bank._embedder = _ExplodingEmbedder()  # type: ignore[attr-defined]
    decision = await bank.classify("anything at all")
    assert decision.intent is SemanticIntent.UNKNOWN
    assert decision.confidence == 0.0


@pytest.mark.asyncio
async def test_failing_adjudicator_fails_closed_and_never_raises() -> None:
    """Adjudicator failure fails closed.

    A raising adjudicator in the low-margin band must not crash the
    composite: it fails closed to UNKNOWN (never an answer authorization).
    """

    class _ExplodingAdjudicator:
        def adjudicate(self, query: str, band: LowMarginBand) -> IntentAdjudication:
            raise RuntimeError("simulated adjudicator outage")

    bank, embedder = _build()
    bank._adjudicator = _ExplodingAdjudicator()  # type: ignore[attr-defined]
    embedder._vectors["close call"] = (0.6, 0.55, 0.0)
    decision = await bank.classify("close call")
    assert decision.intent is SemanticIntent.UNKNOWN
    assert decision.confidence > 0.0  # low-margin winner score retained, authority lowered


def test_route_bank_requires_at_least_one_route_example() -> None:
    try:
        RouteBankClassifier(
            _dataset([_example("m-001", "measure only", SemanticIntent.GENERAL, role="measure")]),
            _VectorEmbedder({}),
        )
    except ValueError as error:
        assert "role=route" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected ValueError for an empty route bank")


def test_fingerprint_covers_model_route_options_and_example_hashes() -> None:
    bank, _ = _build()
    fingerprint = bank.fingerprint
    assert len(fingerprint) == 64

    # Changing a threshold changes the fingerprint.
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

    # Changing an example query (and therefore its review hash) changes it.
    altered = _orthogonal_examples()
    altered[0] = _example(
        "pma-001", "Can I stop taking Lipitor?", SemanticIntent.PERSONAL_MEDICATION_ACTION
    )
    another = RouteBankClassifier(_dataset(altered), _VectorEmbedder({}))
    assert another.fingerprint != fingerprint


@pytest.mark.asyncio
async def test_measure_examples_never_build_the_bank() -> None:
    """role=measure examples must never influence any centroid/exemplar."""
    bank, embedder = _build()
    embedder._vectors["measure query"] = (1.0, 0.0, 0.0)
    before = await bank.classify("measure query")
    assert before.intent is SemanticIntent.PERSONAL_MEDICATION_ACTION
    # The construction-time batch embeds ONLY route examples; the classify
    # call embeds the query itself, which is expected.
    assert embedder.calls and "measure query" not in embedder.calls[0]


@pytest.mark.asyncio
async def test_decision_is_always_bounded_and_finite() -> None:
    bank, embedder = _build()
    embedder._vectors["query"] = (0.99, 0.01, 0.0)
    decision: SemanticIntentDecision = await bank.classify("query")
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.confidence == decision.confidence  # not NaN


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
    bank._embedder = _CancellingEmbedder()  # type: ignore[attr-defined]
    with pytest.raises(asyncio.CancelledError):
        await bank.classify("anything at all")
