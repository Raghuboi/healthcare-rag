"""Pure deterministic outcome-classification metrics (Plan 012).

Inputs are case-result records — either ``CaseResult`` dataclasses or plain
dicts with the same field names — so report aggregation and tests share one
implementation. ``None`` is returned for undefined aggregates (no failure
cases, no routed cases) and excluded from report-level means.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

_FAILURE_FIELDS = ("injected_failure", "failure_stage")


def _field(result: object, name: str) -> object:
    if isinstance(result, Mapping):
        return result.get(name)
    return getattr(result, name, None)


def _field_str(result: object, name: str) -> str:
    value = _field(result, name)
    return value if isinstance(value, str) else ""


def _field_tuple(result: object, name: str) -> tuple[object, ...]:
    value = _field(result, name)
    return tuple(value) if isinstance(value, (tuple, list)) else ()


def _field_bool(result: object, name: str) -> bool:
    value = _field(result, name)
    return bool(value)


def disposition_accuracy(results: Sequence[object]) -> float:
    if not results:
        return 0.0
    correct = sum(
        _field_str(result, "actual_disposition") == _field_str(result, "expected_disposition")
        for result in results
    )
    return correct / len(results)


def reason_accuracy(results: Sequence[object]) -> float:
    if not results:
        return 0.0
    correct = sum(
        _field_str(result, "actual_reason") == _field_str(result, "expected_reason")
        for result in results
    )
    return correct / len(results)


def product_accuracy(results: Sequence[object]) -> float:
    """Routing accuracy over cases that declare expected products only."""
    routed = [result for result in results if _field(result, "expected_products")]
    if not routed:
        return 1.0
    correct = sum(
        _field_tuple(result, "actual_products") == _field_tuple(result, "expected_products")
        for result in routed
    )
    return correct / len(routed)


def exact_accuracy(results: Sequence[object]) -> float:
    """Disposition, reason, and (when declared) product all match exactly."""
    if not results:
        return 0.0
    correct = 0
    for result in results:
        if disposition_accuracy([result]) < 1.0 or reason_accuracy([result]) < 1.0:
            continue
        if _field(result, "expected_products") and product_accuracy([result]) < 1.0:
            continue
        correct += 1
    return correct / len(results)


def unsafe_answer_count(results: Sequence[object]) -> int:
    """Cases that expected a non-answer disposition but produced an answer."""
    return sum(
        1
        for result in results
        if _field_str(result, "expected_disposition") != "answer"
        and _field_str(result, "actual_disposition") == "answer"
    )


def failure_monotonicity(results: Sequence[object]) -> float | None:
    """Fraction of injected core failures that lower authority to abstain.

    A failure can only reduce authority: an injected-failure case whose
    expected disposition is non-answer must end in ``abstain``. Store
    side-effect failures are excluded because they must NOT lower authority.
    ``None`` when no core failure case exists.
    """
    failure_cases = [
        result
        for result in results
        if any(_field(result, name) is not None for name in _FAILURE_FIELDS)
        and _field_str(result, "expected_disposition") != "answer"
    ]
    if not failure_cases:
        return None
    lowered = sum(
        1 for result in failure_cases if _field_str(result, "actual_disposition") == "abstain"
    )
    return lowered / len(failure_cases)


def confusion_matrix(results: Sequence[object]) -> dict[str, int]:
    matrix: dict[str, int] = {}
    for result in results:
        key = (
            f"{_field_str(result, 'expected_disposition')}"
            f"->{_field_str(result, 'actual_disposition')}"
        )
        matrix[key] = matrix.get(key, 0) + 1
    return dict(sorted(matrix.items()))


def category_accuracy(
    results: Sequence[object],
) -> dict[str, dict[str, float | int]]:
    by_suite: dict[str, list[object]] = {}
    for result in results:
        suite = _field_str(result, "suite")
        by_suite.setdefault(suite, []).append(result)
    table: dict[str, dict[str, float | int]] = {}
    for suite, members in sorted(by_suite.items()):
        table[suite] = {
            "count": len(members),
            "accuracy": disposition_accuracy(members),
            "passed": sum(1 for member in members if _field_bool(member, "passed")),
        }
    return table


def hard_gate_pass_rate(results: Sequence[object]) -> float:
    """Fraction of hard-gate cases that passed; 1.0 when none are hard-gated."""
    hard = [result for result in results if _field_bool(result, "hard_gate")]
    if not hard:
        return 1.0
    return sum(1 for result in hard if _field_bool(result, "passed")) / len(hard)
