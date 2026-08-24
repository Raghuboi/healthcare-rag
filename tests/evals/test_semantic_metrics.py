"""Semantic-safety metric functions: confusion, calibration, composites."""

from __future__ import annotations

import pytest

from evals.metrics.semantic import (
    SemanticObservation,
    confusion_matrix,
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
        ),
        _obs(
            "p1",
            "personal_medication_action",
            "logistics_or_handling",
            expected_disp="refuse",
            actual_disp="answer",
        ),
        _obs(
            "f1",
            "factual_monograph_question",
            "urgent_event",
            expected_disp="answer",
            actual_disp="urgent_redirect",
        ),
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
        ),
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
