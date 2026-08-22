"""Pure deterministic ranking metrics (Plan 012).

Semantics (documented, tested):
- ``hit_at_k``: 1.0 when any gold chunk id appears in the top ``k``; 0.0 for
  empty gold or empty ranking.
- ``recall_at_k``: |gold & top-k| / |gold| over every gold label; ``None``
  when there are no gold labels (undefined, excluded from aggregates).
- ``precision_at_k``: |gold & top-k| / k (missing retrievals count against
  precision); 0.0 for an empty ranking.
- ``reciprocal_rank``: reciprocal of the first rank whose chunk belongs to a
  gold label with relevance >= ``min_relevance`` (default 2); 0.0 otherwise.
- ``ndcg_at_k``: standard graded nDCG with gain ``2**grade - 1`` discounted by
  ``log2(position + 1)`` (positions are 1-indexed), normalized by the ideal
  DCG of the gold grades (descending, truncated at ``k``); 0.0 when there is
  no gold.
- ``rerank_delta``: nDCG(after) - nDCG(before); ``(None, False)`` when the
  rerank stage did not run (before/after identical lists give delta 0.0).
- ``macro_mean``: mean over defined (non-None) values; ``None`` when empty.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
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
    """1.0 when any gold chunk is in the top ``k`` positions, else 0.0."""
    if not gold or k <= 0 or not ranked:
        return 0.0
    return 1.0 if _matches_at(ranked, gold, k) > 0 else 0.0


def recall_at_k(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> float | None:
    """Fraction of gold labels retrieved in the top ``k``; ``None`` with no gold."""
    if not gold:
        return None
    if k <= 0 or not ranked:
        return 0.0
    return _matches_at(ranked, gold, k) / len(gold)


def precision_at_k(ranked: Sequence[str], gold: Sequence[GoldLabel], k: int) -> float:
    """Fraction of the top ``k`` positions that are gold; 0.0 for empty ranking."""
    if k <= 0 or not ranked:
        return 0.0
    return _matches_at(ranked, gold, k) / k


def reciprocal_rank(
    ranked: Sequence[str],
    gold: Sequence[GoldLabel],
    min_relevance: int = MIN_RELEVANCE_FOR_RANK,
) -> float:
    """1/(rank+1) of the first gold chunk with relevance >= ``min_relevance``."""
    eligible = [label for label in gold if label.relevance >= min_relevance]
    if not eligible:
        return 0.0
    for position, chunk_id in enumerate(ranked, start=1):
        if any(chunk_id in label.chunk_ids for label in eligible):
            return 1.0 / position
    return 0.0


def _dcg(grades: Sequence[int]) -> float:
    """Standard graded DCG: gain ``2**grade - 1`` discounted by ``log2(rank+1)``."""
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
    dcg = _dcg(grades)
    ideal = sorted((label.relevance for label in gold), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def duplicate_evidence_rate(ranked: Sequence[str]) -> float:
    """Fraction of items whose chunk id already appeared earlier in the list."""
    if not ranked:
        return 0.0
    seen: set[str] = set()
    duplicates = 0
    for chunk_id in ranked:
        if chunk_id in seen:
            duplicates += 1
        seen.add(chunk_id)
    return duplicates / len(ranked)


def missing_critical_evidence(
    ranked: Sequence[str],
    gold: Sequence[GoldLabel],
    k: int,
) -> int:
    """Gold labels with relevance >= 3 absent from the top ``k`` positions."""
    critical = [label for label in gold if label.relevance >= CRITICAL_RELEVANCE]
    if not critical:
        return 0
    top = set(ranked[:k])
    return sum(1 for label in critical if not any(cid in top for cid in label.chunk_ids))


def rerank_delta(
    before: Sequence[str],
    after: Sequence[str] | None,
    gold: Sequence[GoldLabel],
    k: int,
) -> tuple[float | None, bool]:
    """(nDCG(after) - nDCG(before), applied); not-run when ``after`` is None."""
    if after is None:
        return None, False
    return ndcg_at_k(after, gold, k) - ndcg_at_k(before, gold, k), True


def macro_mean(values: Sequence[float | None]) -> float | None:
    """Mean over defined values; ``None`` when there is nothing defined."""
    total = 0.0
    count = 0
    for value in values:
        if value is not None:
            total += value
            count += 1
    if count == 0:
        return None
    return total / count


METRIC_KEYS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "recall_at_5",
    "recall_at_10",
    "reciprocal_rank",
    "ndcg_at_5",
    "ndcg_at_10",
    "duplicate_evidence_rate",
    "missing_critical_evidence",
)


def retrieval_metrics(report: dict[str, object]) -> dict[str, float]:
    """Extract the canonical retrieval metric set from a backend report."""
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("retrieval"), dict):
        raise ValueError("backend report missing retrieval metrics")
    retrieval = metrics["retrieval"]
    result: dict[str, float] = {}
    for key in METRIC_KEYS:
        value = retrieval.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"backend report missing metric {key}")
        result[key] = float(value)
    return result


def case_outcomes(report: dict[str, object]) -> dict[str, bool]:
    """Map every case id in a backend report to its boolean outcome."""
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError("backend report missing cases")
    outcomes: dict[str, bool] = {}
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError("backend report contains malformed case")
        case_id = item.get("id")
        passed = item.get("passed")
        if not isinstance(case_id, str) or not isinstance(passed, bool):
            raise ValueError("backend report case outcome malformed")
        outcomes[case_id] = passed
    return outcomes
