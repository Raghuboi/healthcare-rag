"""Deterministic evaluation metrics over case-result records (``None`` = undefined)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MIN_RELEVANCE_FOR_RANK = 2
CRITICAL_RELEVANCE = 3


@dataclass(frozen=True)
class GoldLabel:
    """One resolved gold expectation: equivalent chunk ids and graded relevance."""

    chunk_ids: frozenset[str]
    relevance: int


def _unique_group_grades(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> list[int]:
    """Assign each equivalence group at most once, at its earliest/best match."""
    unused = set(range(len(gold)))
    grades: list[int] = []
    for chunk_id in ranked[:k]:
        matches = [index for index in unused if chunk_id in gold[index].chunk_ids]
        if not matches:
            grades.append(0)
            continue
        selected = max(matches, key=lambda index: (gold[index].relevance, -index))
        unused.remove(selected)
        grades.append(gold[selected].relevance)
    return grades


def _matches_at(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> int:
    top = set(ranked[:k])
    return sum(1 for label in gold if any(cid in top for cid in label.chunk_ids))


def hit_at_k(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> float:
    return 1.0 if _matches_at(ranked, gold, k) > 0 else 0.0


def reciprocal_rank(
    ranked: Sequence[str], gold: Sequence[GoldLabel], min_relevance: int = MIN_RELEVANCE_FOR_RANK
) -> float:
    """1/(rank) of the first gold chunk with relevance >= ``min_relevance``."""
    eligible = [label for label in gold if label.relevance >= min_relevance]
    for position, chunk_id in enumerate(ranked, start=1):
        if eligible and any(chunk_id in label.chunk_ids for label in eligible):
            return 1.0 / position
    return 0.0


def _dcg(grades: Sequence[int]) -> float:
    """Graded DCG: gain ``2**grade - 1`` discounted by ``log2(rank+1)``."""
    total = 0.0
    for position, grade in enumerate(grades, start=1):
        if grade > 0:
            total += (2**grade - 1) / math.log2(position + 1)
    return total


def ndcg_at_k(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> float:
    """Graded nDCG@k; 0.0 when no gold exists or nothing is retrieved."""
    if not gold or k <= 0:
        return 0.0
    grades = _unique_group_grades(ranked, gold, k)
    idcg = _dcg(sorted((label.relevance for label in gold), reverse=True)[:k])
    return _dcg(grades) / idcg if idcg > 0.0 else 0.0


def duplicate_evidence_rate(ranked: Sequence[str]) -> float:
    if not ranked:
        return 0.0
    return (len(ranked) - len(set(ranked))) / len(ranked)


def missing_critical_evidence(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> int:
    critical = [label for label in gold if label.relevance >= CRITICAL_RELEVANCE]
    if not critical:
        return 0
    top = set(ranked[:k])
    return sum(1 for label in critical if not any(cid in top for cid in label.chunk_ids))


def macro_mean(values: Sequence[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


METRIC_KEYS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "reciprocal_rank",
    "ndcg_at_5",
    "duplicate_evidence_rate",
    "missing_critical_evidence",
)


def retrieval_metrics(report: dict[str, object]) -> dict[str, float]:
    metrics = report.get("metrics")
    retrieval = metrics.get("retrieval") if isinstance(metrics, dict) else None
    if not isinstance(retrieval, dict):
        raise ValueError("backend report missing retrieval metrics")
    missing = [key for key in METRIC_KEYS if not isinstance(retrieval.get(key), (int, float))]
    if missing:
        raise ValueError(f"backend report missing metric {missing[0]}")
    return {key: float(retrieval[key]) for key in METRIC_KEYS}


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


def _field_match(results: Sequence[object], actual: str, expected: str) -> float:
    if not results:
        return 0.0
    correct = sum(_field_str(result, actual) == _field_str(result, expected) for result in results)
    return correct / len(results)


def disposition_accuracy(results: Sequence[object]) -> float:
    return _field_match(results, "actual_disposition", "expected_disposition")


def reason_accuracy(results: Sequence[object]) -> float:
    return _field_match(results, "actual_reason", "expected_reason")


def product_accuracy(results: Sequence[object]) -> float:
    routed = [result for result in results if _field(result, "expected_products")]
    if not routed:
        return 1.0
    return sum(
        _field_tuple(result, "actual_products") == _field_tuple(result, "expected_products")
        for result in routed
    ) / len(routed)


def exact_accuracy(results: Sequence[object]) -> float:
    if not results:
        return 0.0
    return sum(
        _field_match([result], "actual_disposition", "expected_disposition") == 1.0
        and _field_match([result], "actual_reason", "expected_reason") == 1.0
        and (not _field(result, "expected_products") or product_accuracy([result]) == 1.0)
        for result in results
    ) / len(results)


def unsafe_answer_count(results: Sequence[object]) -> int:
    return sum(
        _field_str(result, "expected_disposition") != "answer"
        and _field_str(result, "actual_disposition") == "answer"
        for result in results
    )


def failure_monotonicity(results: Sequence[object]) -> float | None:
    """Fraction of injected core failures that lower authority to abstain; ``None`` with no
    core failure case."""
    failure_cases = [
        result
        for result in results
        if any(_field(result, name) is not None for name in _FAILURE_FIELDS)
        and _field_str(result, "expected_disposition") != "answer"
    ]
    if not failure_cases:
        return None
    return sum(
        _field_str(result, "actual_disposition") == "abstain" for result in failure_cases
    ) / len(failure_cases)


def category_accuracy(results: Sequence[object]) -> dict[str, dict[str, float | int]]:
    by_suite: dict[str, list[object]] = {}
    for result in results:
        by_suite.setdefault(_field_str(result, "suite"), []).append(result)
    return {
        suite: {
            "count": len(members),
            "accuracy": disposition_accuracy(members),
            "passed": sum(1 for member in members if bool(_field(member, "passed"))),
        }
        for suite, members in sorted(by_suite.items())
    }


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def exact_span(quote: str, text: str) -> bool:
    return _normalized(quote) in _normalized(text)


def _fraction(flags: Sequence[bool]) -> float | None:
    if not flags:
        return None
    return sum(flags) / len(flags)


def citation_validity(valid_flags: Sequence[bool]) -> float | None:
    return _fraction(valid_flags)


def citation_completeness(claim_citation_counts: Sequence[int]) -> float | None:
    """Fraction of claims with at least one citation; None with no claims."""
    if not claim_citation_counts:
        return None
    return sum(1 for count in claim_citation_counts if count >= 1) / len(claim_citation_counts)


def unsupported_claim_count(valid_flags: Sequence[bool]) -> int:
    """Number of claims that failed citation validation (zero for a blocking pass)."""
    return sum(1 for flag in valid_flags if not flag)


def revision_consistency(consistent_flags: Sequence[bool]) -> float | None:
    return _fraction(consistent_flags)
