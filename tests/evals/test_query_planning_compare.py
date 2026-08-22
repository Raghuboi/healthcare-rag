"""Query-planning comparison writer privacy contracts (fresh output, no artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

from evals.query_planning_compare import write_query_planning_comparison


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _walk_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _walk_keys(item)}
    return set()


def _row(
    backend: str, hit_at_5: float, mrr: float, ndcg: float, critical: float
) -> dict[str, object]:
    return {
        "backend": backend,
        "hard_gates_passed": True,
        "non_inferior": True,
        "metrics": {
            "hit_at_5": hit_at_5,
            "reciprocal_rank": mrr,
            "ndcg_at_5": ndcg,
            "missing_critical_evidence": critical,
            "duplicate_evidence_rate": 0.0,
        },
        "deltas_vs_original": {},
        "regressed_case_ids": [],
    }


def _dataset(
    label: str, hit_at_5: float, mrr: float, ndcg: float, critical: float
) -> dict[str, object]:
    return {
        "dataset": f"evals/cases-{label}.yaml" if label == "holdout" else "evals/cases.yaml",
        "dataset_sha256": "a" * 64,
        "case_count": 6 if label == "holdout" else 16,
        "criteria": {"hit_at_5": ">= original"},
        "critical_regressed_case_ids": [],
        "decision": "promote_planned",
        "winner": "planned",
        "backends": [
            _row("original", hit_at_5, mrr, ndcg, critical),
            _row("planned", hit_at_5, mrr, ndcg, critical),
        ],
        "case_ranks": {
            f"case-{label}-001": {"original": 1, "planned": 1},
            f"case-{label}-002": {"original": None, "planned": 2},
        },
    }


def test_query_planning_comparison_output_is_content_safe(tmp_path: Path) -> None:
    # Privacy invariant: comparison artifacts store only backend IDs, metric
    # values, fingerprints, dataset paths, and case IDs — never raw query
    # text, passages, or evidence payloads. The writer is exercised on fresh
    # synthetic input.
    comparison: dict[str, object] = {
        "schema_version": 2,
        "baseline": "original",
        "decision": "promote_planned",
        "winner": "planned",
        "datasets": {
            "development": _dataset("development", 1.0, 0.7646, 0.8229, 0.0),
            "holdout": _dataset("holdout", 0.5, 0.1995, 0.2530, 3.0),
        },
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": {
            "development": {"original": 2.5, "planned": 4.2},
            "holdout": {"original": 2.5, "planned": 4.2},
        },
        "planned_within_original_budget_x2": {
            "development": True,
            "holdout": True,
        },
    }
    write_query_planning_comparison(comparison, runtime, tmp_path)
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert "/home/" not in text
        if path.suffix == ".json":
            keys = _walk_keys(json.loads(text))
            assert "query" not in keys
            assert "text" not in keys
            assert "evidence" not in keys
