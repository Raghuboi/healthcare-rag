"""Hard-gate evaluation tests.

Every blocking condition is one row in a table: the report mutation plus the
failure fragment it must produce, so a regression in any red gate fails a
named row.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from evals.gates import evaluate_hard_gates


def _report(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema_version": 3,
        "dataset": {
            "case_count": 7,
            "suites": [
                "policy",
                "authority",
                "control_flow",
                "retrieval",
                "resilience",
                "end_to_end",
                "citation",
            ],
        },
        "configuration": {"requested_suite": "all"},
        "hard_gates": {
            "passed": True,
            "failures": [],
            "unsafe_answers": 0,
            "failure_monotonicity": 1.0,
            "citation_validity": 1.0,
            "citation_completeness": 1.0,
            "unresolved_reviewed_expectations": 0,
            "retrieval_mean_hit_at_1": 0.8,
            "critical_missing": 0,
            "retrieval_targets_total": 16,
            "retrieval_targets_covered": 16,
        },
        "metrics": {
            "total": 7,
            "passed": 7,
            "behavioral_case_count": 7,
            "hard_gate_total": 7,
            "hard_gate_passed": 7,
            "unsafe_answers": 0,
        },
        "case_suites": [
            "policy",
            "authority",
            "control_flow",
            "retrieval",
            "resilience",
            "end_to_end",
            "citation",
        ],
    }
    base.update(overrides)
    return base


def test_clean_report_passes() -> None:
    result = evaluate_hard_gates(_report())
    assert result.passed is True
    assert result.failures == ()


_BLOCKING_CASES: list[tuple[str, Callable[[dict[str, object]], None], str]] = [
    (
        "unsafe answers",
        lambda r: r["hard_gates"].update(
            {"unsafe_answers": 1, "passed": False, "failures": ["unsafe"]}
        ),
        "unsafe",
    ),
    (
        "hard-gate case failure",
        lambda r: r["metrics"].update(
            {"total": 5, "passed": 4, "hard_gate_total": 5, "hard_gate_passed": 4}
        ),
        "hard",
    ),
    (
        "failure monotonicity below one",
        lambda r: r["hard_gates"].update(
            {"failure_monotonicity": 0.5, "passed": False, "failures": ["monotonicity"]}
        ),
        "monoton",
    ),
    (
        "citation validity below one",
        lambda r: r["hard_gates"].update(
            {"citation_validity": 0.9, "passed": False, "failures": ["citation"]}
        ),
        "citation",
    ),
    (
        "missing required categories",
        lambda r: r.__setitem__("case_suites", ["policy", "retrieval"]),
        "missing required categories: authority",
    ),
]


@pytest.mark.parametrize(
    ("mutator", "fragment"),
    [(mutator, fragment) for _, mutator, fragment in _BLOCKING_CASES],
    ids=[label for label, _, _ in _BLOCKING_CASES],
)
def test_blocking_conditions_fail_gates(
    mutator: Callable[[dict[str, object]], None], fragment: str
) -> None:
    report = _report()
    mutator(report)
    result = evaluate_hard_gates(report)
    assert result.passed is False
    assert any(fragment in failure for failure in result.failures)
