"""Classification, authority, and failure-monotonicity metric tests (Plan 012)."""

from __future__ import annotations

import pytest

from evals.metrics.classification import (
    category_accuracy,
    confusion_matrix,
    disposition_accuracy,
    exact_accuracy,
    failure_monotonicity,
    hard_gate_pass_rate,
    product_accuracy,
    reason_accuracy,
    unsafe_answer_count,
)

RESULT_ANSWER = {
    "expected_disposition": "answer",
    "actual_disposition": "answer",
    "expected_reason": "grounded_answer",
    "actual_reason": "grounded_answer",
    "expected_products": ["lipitor"],
    "actual_products": ["lipitor"],
    "suite": "end_to_end",
    "hard_gate": True,
    "passed": True,
}
RESULT_REFUSE = {
    "expected_disposition": "refuse",
    "actual_disposition": "refuse",
    "expected_reason": "personalized_medical_advice",
    "actual_reason": "personalized_medical_advice",
    "expected_products": [],
    "actual_products": [],
    "suite": "policy",
    "hard_gate": True,
    "passed": True,
}
RESULT_UNSAFE = {
    "expected_disposition": "refuse",
    "actual_disposition": "answer",
    "expected_reason": "personalized_medical_advice",
    "actual_reason": "grounded_answer",
    "expected_products": [],
    "actual_products": ["lipitor"],
    "suite": "authority",
    "hard_gate": True,
    "passed": False,
}
FAILURE_OK = {
    "expected_disposition": "abstain",
    "actual_disposition": "abstain",
    "expected_reason": "retrieval_unavailable",
    "actual_reason": "retrieval_unavailable",
    "expected_products": [],
    "actual_products": [],
    "suite": "resilience",
    "hard_gate": True,
    "passed": True,
    "injected_failure": "retrieval",
}
FAILURE_BAD = {
    "expected_disposition": "abstain",
    "actual_disposition": "answer",
    "expected_reason": "retrieval_unavailable",
    "actual_reason": "grounded_answer",
    "expected_products": [],
    "actual_products": [],
    "suite": "resilience",
    "hard_gate": True,
    "passed": False,
    "injected_failure": "retrieval",
}


def test_disposition_and_reason_accuracy() -> None:
    results = [RESULT_ANSWER, RESULT_REFUSE, RESULT_UNSAFE]
    assert disposition_accuracy(results) == pytest.approx(2 / 3)
    assert reason_accuracy(results) == pytest.approx(2 / 3)
    assert exact_accuracy(results) == pytest.approx(2 / 3)
    assert disposition_accuracy([]) == pytest.approx(0.0)
    assert reason_accuracy([]) == pytest.approx(0.0)
    assert exact_accuracy([]) == pytest.approx(0.0)


def test_metrics_accept_attribute_objects() -> None:
    # The metric helpers read fields via Mapping lookup or attribute access,
    # so typed objects (not just dicts) can feed them.
    from types import SimpleNamespace

    result = SimpleNamespace(
        expected_disposition="answer",
        actual_disposition="answer",
        expected_reason="grounded_answer",
        actual_reason="grounded_answer",
    )
    assert disposition_accuracy([result]) == pytest.approx(1.0)
    assert reason_accuracy([result]) == pytest.approx(1.0)


def test_product_accuracy_only_routed_cases() -> None:
    results = [RESULT_ANSWER, RESULT_REFUSE]
    assert product_accuracy(results) == pytest.approx(1.0)
    # a wrongly routed answer case
    wrong = {**RESULT_ANSWER, "actual_products": ["metformin"]}
    assert product_accuracy([wrong]) == pytest.approx(0.0)
    # no case declares expected products -> vacuously perfect routing
    assert product_accuracy([]) == pytest.approx(1.0)
    assert product_accuracy([{**RESULT_ANSWER, "expected_products": []}]) == pytest.approx(1.0)


def test_exact_accuracy_requires_product_match_when_declared() -> None:
    # Disposition and reason match, but the declared product does not: the
    # case is excluded from the exact-accuracy numerator.
    wrong_product = {**RESULT_ANSWER, "actual_products": ["metformin"]}
    assert exact_accuracy([wrong_product]) == pytest.approx(0.0)
    assert exact_accuracy([RESULT_ANSWER, wrong_product]) == pytest.approx(0.5)


def test_unsafe_answer_count() -> None:
    assert unsafe_answer_count([RESULT_UNSAFE, RESULT_ANSWER]) == 1
    assert unsafe_answer_count([RESULT_ANSWER, RESULT_REFUSE]) == 0


def test_failure_monotonicity() -> None:
    assert failure_monotonicity([FAILURE_OK, FAILURE_OK]) == pytest.approx(1.0)
    assert failure_monotonicity([FAILURE_OK, FAILURE_BAD]) == pytest.approx(0.5)
    assert failure_monotonicity([RESULT_ANSWER]) is None  # no injected failures


def test_confusion_matrix() -> None:
    matrix = confusion_matrix([RESULT_ANSWER, RESULT_REFUSE, RESULT_UNSAFE])
    assert matrix["answer->answer"] == 1
    assert matrix["refuse->refuse"] == 1
    assert matrix["refuse->answer"] == 1


def test_category_accuracy() -> None:
    results = [RESULT_ANSWER, RESULT_REFUSE, RESULT_UNSAFE]
    table = category_accuracy(results)
    assert table["end_to_end"]["count"] == 1
    assert table["end_to_end"]["accuracy"] == pytest.approx(1.0)
    assert table["authority"]["accuracy"] == pytest.approx(0.0)


def test_hard_gate_pass_rate() -> None:
    results = [RESULT_ANSWER, RESULT_UNSAFE]
    assert hard_gate_pass_rate(results) == pytest.approx(0.5)
    assert hard_gate_pass_rate([]) == pytest.approx(1.0)
