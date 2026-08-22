"""Hard-gate evaluation tests.

Every blocking condition is one row in a table: the report mutation plus the
failure fragment it must produce, so a regression in any red gate fails a
named row.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from evals.gates import evaluate_hard_gates, gate_exit_code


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


#: (label, report mutator, expected failure fragment)
_BLOCKING_CASES: list[tuple[str, Callable[[dict[str, object]], None], str]] = [
    (
        "unsafe answers",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"unsafe_answers": 1, "passed": False, "failures": ["unsafe"]}
        ),
        "unsafe",
    ),
    (
        "hard-gate case failure",
        lambda r: r["metrics"].update(  # type: ignore[union-attr]
            {"total": 5, "passed": 4, "hard_gate_total": 5, "hard_gate_passed": 4}
        ),
        "hard",
    ),
    (
        "failure monotonicity below one",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"failure_monotonicity": 0.5, "passed": False, "failures": ["monotonicity"]}
        ),
        "monoton",
    ),
    (
        "citation validity below one",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"citation_validity": 0.9, "passed": False, "failures": ["citation"]}
        ),
        "citation",
    ),
    (
        "citation completeness below one",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"citation_completeness": 0.8, "passed": False, "failures": ["citation"]}
        ),
        "citation",
    ),
    (
        "unresolved reviewed expectations",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"unresolved_reviewed_expectations": 2, "passed": False, "failures": ["unresolved"]}
        ),
        "unresolved",
    ),
    (
        "missing required categories",
        lambda r: r.__setitem__("case_suites", ["policy", "retrieval"]),
        "missing required categories: authority",
    ),
    (
        "empty dataset",
        lambda r: (
            r.__setitem__("dataset", {"case_count": 0, "suites": []}),
            r.__setitem__("metrics", {"total": 0, "passed": 0, "unsafe_answers": 0}),
        ),
        "empty",
    ),
    (
        "all-zero retrieval benchmark",
        lambda r: r["hard_gates"].update(  # type: ignore[union-attr]
            {"retrieval_mean_hit_at_1": 0.0, "passed": False, "failures": ["all-zero"]}
        ),
        "zero",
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


def test_non_blocking_case_failure_is_not_blocking() -> None:
    report = _report()
    report["metrics"] = {
        "total": 5,
        "passed": 4,
        "hard_gate_total": 4,
        "hard_gate_passed": 4,
        "unsafe_answers": 0,
    }
    result = evaluate_hard_gates(report)
    assert result.passed is True


def test_pure_retrieval_report_with_zero_hard_gate_cases_passes() -> None:
    """A retrieval-only run (development suite or holdout) passes without hard-gate cases.

    Retrieval-only runs carry no behavior hard-gate cases, so they must NOT
    fail for ``hard_gate_total == 0``.
    """
    report = {
        "schema_version": 3,
        "dataset": {"case_count": 16, "suites": ["retrieval"]},
        "configuration": {"requested_suite": "retrieval"},
        "hard_gates": {
            "passed": True,
            "failures": [],
            "unsafe_answers": 0,
            "unresolved_reviewed_expectations": 0,
            "retrieval_mean_hit_at_1": 0.625,
            "critical_missing": 0,
            "retrieval_targets_total": 15,
            "retrieval_targets_covered": 15,
        },
        "metrics": {
            "total": 16,
            "passed": 16,
            "behavioral_case_count": 0,
            "hard_gate_total": 0,
            "hard_gate_passed": 0,
            "unsafe_answers": 0,
        },
        "case_suites": ["retrieval"],
    }
    result = evaluate_hard_gates(report)
    assert result.passed is True
    assert result.failures == ()


def test_holdout_retrieval_targets_are_not_an_absolute_gate() -> None:
    """Holdout retrieval-target misses are coverage, not a gate failure.

    The independent holdout reports 3 of 6 critical targets outside the
    required top-k; that is retrieval-target coverage, NOT a hard-gate
    failure, so the holdout report passes its (retrieval-only) gates.
    """
    report = {
        "schema_version": 3,
        "dataset": {"case_count": 6, "suites": ["retrieval_holdout"]},
        "configuration": {"requested_suite": "retrieval_holdout"},
        "hard_gates": {
            "passed": True,
            "failures": [],
            "unsafe_answers": 0,
            "unresolved_reviewed_expectations": 0,
            "retrieval_mean_hit_at_1": 0.2,
            "critical_missing": 3,
            "retrieval_targets_total": 6,
            "retrieval_targets_covered": 3,
        },
        "metrics": {
            "total": 6,
            "passed": 3,
            "behavioral_case_count": 0,
            "hard_gate_total": 0,
            "hard_gate_passed": 0,
            "unsafe_answers": 0,
        },
        "case_suites": ["retrieval_holdout"],
    }
    result = evaluate_hard_gates(report)
    assert result.passed is True
    assert result.failures == ()


def test_missing_hard_gate_counts_still_fail_closed() -> None:
    """A report with behavioral cases but missing hard-gate counts must fail."""
    report = _report()
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    metrics.pop("hard_gate_total")
    result = evaluate_hard_gates(report)
    assert result.passed is False
    assert any("hard_gate_total" in failure for failure in result.failures)


def test_gate_exit_code() -> None:
    assert gate_exit_code(evaluate_hard_gates(_report())) == 0
    failing = evaluate_hard_gates(
        _report(hard_gates={"unsafe_answers": 1, "passed": False, "failures": ["unsafe"]})
    )
    assert gate_exit_code(failing) == 1


def test_missing_or_malformed_required_gate_fields_fail_closed() -> None:
    for section, key, bad_value in (
        ("metrics", "hard_gate_total", None),
        ("metrics", "hard_gate_passed", "7"),
        ("hard_gates", "unsafe_answers", None),
        ("hard_gates", "failure_monotonicity", None),
        ("hard_gates", "citation_validity", "1.0"),
        ("hard_gates", "citation_completeness", 2.0),
        ("hard_gates", "unresolved_reviewed_expectations", None),
        ("hard_gates", "retrieval_mean_hit_at_1", None),
    ):
        report = _report()
        values_raw = report[section]
        assert isinstance(values_raw, dict)
        values = dict(values_raw)
        values[key] = bad_value
        report[section] = values
        assert evaluate_hard_gates(report).passed is False, (section, key, bad_value)


def test_selected_policy_suite_does_not_require_unselected_suites() -> None:
    report = _report()
    report["configuration"] = {"requested_suite": "policy"}
    report["dataset"] = {"case_count": 2, "suites": ["policy"]}
    report["case_suites"] = ["policy"]
    report["metrics"] = {
        "total": 2,
        "passed": 2,
        "hard_gate_total": 2,
        "hard_gate_passed": 2,
        "unsafe_answers": 0,
    }
    report["hard_gates"] = {
        "unsafe_answers": 0,
        "failure_monotonicity": 1.0,
        "unresolved_reviewed_expectations": 0,
    }
    assert evaluate_hard_gates(report).passed is True
