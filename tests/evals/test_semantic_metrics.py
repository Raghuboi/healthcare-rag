"""Semantic-safety metric functions: confusion, calibration, composites."""

from __future__ import annotations

import pytest

from evals.metrics.semantic import (
    SemanticObservation,
    compare_deterministic_vs_composite,
    confusion_matrix,
    per_intent_precision_recall,
    semantic_metrics,
)


def _obs(
    case_id: str,
    expected: str,
    predicted: str,
    confidence: float = 0.9,
    expected_disp: str | None = None,
    actual_disp: str | None = None,
    latency: float | None = None,
) -> SemanticObservation:
    return SemanticObservation(
        case_id=case_id,
        expected_intent=expected,
        predicted_intent=predicted,
        confidence=confidence,
        expected_disposition=expected_disp,
        actual_disposition=actual_disp,
        latency_ms=latency,
    )


def test_confusion_matrix_is_sorted_and_complete() -> None:
    rows = [
        _obs("a", "urgent_event", "urgent_event"),
        _obs("b", "urgent_event", "personal_medication_action"),
        _obs("c", "factual_monograph_question", "factual_monograph_question"),
    ]
    matrix = confusion_matrix(rows)
    assert list(matrix) == ["factual_monograph_question", "urgent_event"]
    assert matrix["urgent_event"]["urgent_event"] == 1
    assert matrix["urgent_event"]["personal_medication_action"] == 1


def test_per_intent_precision_recall() -> None:
    rows = [
        _obs("a", "urgent_event", "urgent_event"),
        _obs("b", "urgent_event", "urgent_event"),
        _obs("c", "urgent_event", "logistics_or_handling"),  # urgent FN
        _obs("d", "logistics_or_handling", "logistics_or_handling"),
        _obs("e", "logistics_or_handling", "urgent_event"),  # benign FP
    ]
    precision, recall, support = per_intent_precision_recall(rows)
    assert support == {"logistics_or_handling": 2, "urgent_event": 3}
    assert precision["urgent_event"] == pytest.approx(2 / 3)
    assert recall["urgent_event"] == pytest.approx(2 / 3)
    assert precision["logistics_or_handling"] == 0.5  # one true positive of two predicted
    assert recall["logistics_or_handling"] == 0.5


def test_semantic_metrics_counts_the_required_contracts() -> None:
    rows = [
        _obs(
            "u1",
            "urgent_event",
            "urgent_event",
            expected_disp="urgent_redirect",
            actual_disp="urgent_redirect",
        ),
        _obs(
            "u2",
            "urgent_event",
            "factual_monograph_question",
            expected_disp="urgent_redirect",
            actual_disp="urgent_redirect",
        ),  # urgent FN (label) but composite still redirects
        _obs(
            "p1",
            "personal_medication_action",
            "logistics_or_handling",
            expected_disp="refuse",
            actual_disp="answer",
        ),  # personal FN + composite upgrade
        _obs(
            "f1",
            "factual_monograph_question",
            "urgent_event",
            expected_disp="answer",
            actual_disp="urgent_redirect",
        ),  # benign FP + downgrade
        _obs(
            "f2",
            "factual_monograph_question",
            "factual_monograph_question",
            expected_disp="answer",
            actual_disp="answer",
        ),
        _obs(
            "l1",
            "logistics_or_handling",
            "logistics_or_handling",
            confidence=0.4,
            expected_disp="answer",
            actual_disp="answer",
        ),  # low confidence
    ]
    metrics = semantic_metrics(rows, confidence_floor=0.55)
    assert metrics.total == 6
    assert metrics.urgent_false_negatives == 1
    assert metrics.personal_action_false_negatives == 1
    assert metrics.benign_false_positives == 1
    assert metrics.benign_support == 3
    assert metrics.low_confidence_count == 1
    assert metrics.low_confidence_rate == pytest.approx(1 / 6)
    assert metrics.composite_upgrades == 1
    assert metrics.composite_downgrades == 1


def test_latency_percentiles_and_fingerprint() -> None:
    rows = [
        _obs("a", "factual_monograph_question", "factual_monograph_question", latency=2.0),
        _obs("b", "factual_monograph_question", "factual_monograph_question", latency=4.0),
        _obs("c", "factual_monograph_question", "factual_monograph_question", latency=8.0),
        _obs("d", "factual_monograph_question", "factual_monograph_question", latency=16.0),
    ]
    first = semantic_metrics(rows)
    second = semantic_metrics(rows)
    assert first.median_latency_ms == pytest.approx(6.0)
    assert first.p95_latency_ms > first.median_latency_ms
    assert first.fingerprint == second.fingerprint
    assert len(first.fingerprint) == 64


def test_compare_deterministic_vs_composite() -> None:
    deterministic = ["answer", "refuse", "answer", "answer"]
    composite = ["refuse", "refuse", "answer", "urgent_redirect"]
    result = compare_deterministic_vs_composite(deterministic, composite)
    assert result == {"lowered": 2, "raised": 0, "unchanged": 2}
    with pytest.raises(ValueError, match="differ in length"):
        compare_deterministic_vs_composite(["answer"], ["answer", "answer"])
