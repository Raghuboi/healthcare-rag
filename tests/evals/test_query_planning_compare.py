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
    backend: str,
    hit_at_5: float,
    mrr: float,
    ndcg: float,
    critical: float,
    *,
    holdout: bool = False,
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
        "retrieval_targets": {
            "total": 6 if holdout else 15,
            "covered": 3 if holdout else 15,
        },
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
        "retrieval_targets": {
            "original": {"total": 6, "covered": 3}
            if label == "holdout"
            else {"total": 15, "covered": 15},
            "planned": {"total": 6, "covered": 3}
            if label == "holdout"
            else {"total": 15, "covered": 15},
        },
        "decision": "promote_planned",
        "winner": "planned",
        "backends": [
            _row("original", hit_at_5, mrr, ndcg, critical, holdout=label == "holdout"),
            _row("planned", hit_at_5, mrr, ndcg, critical, holdout=label == "holdout"),
        ],
        "case_ranks": {
            f"case-{label}-001": {"original": 1, "planned": 1},
            f"case-{label}-002": {"original": None, "planned": 2},
        },
    }


def _latency_block() -> dict[str, object]:
    return {
        "schema_version": 1,
        "budget_ms_per_query": 25.0,
        "budget_factor_vs_original": 3.0,
        "planner_fingerprint": "f" * 64,
        "warm_repetitions": 7,
        "machine": "linux-x86_64; CPython 3.12.5",
        "datasets": {
            "development": {
                "queries": 16,
                "original": {"median_ms": 2.5, "p95_ms": 4.2},
                "planned": {
                    "median_ms": 6.1,
                    "p95_ms": 9.8,
                    "variants_per_query": {"median": 1.0, "p95": 2.0},
                    "ranking_calls_per_query": {"median": 2.0, "p95": 3.0},
                },
                "budget_exceeded": False,
            },
            "holdout": {
                "queries": 6,
                "original": {"median_ms": 2.4, "p95_ms": 3.9},
                "planned": {
                    "median_ms": 5.8,
                    "p95_ms": 8.9,
                    "variants_per_query": {"median": 1.0, "p95": 1.0},
                    "ranking_calls_per_query": {"median": 2.0, "p95": 2.0},
                },
                "budget_exceeded": False,
            },
        },
        "findings": [
            "development: planned warm median 6.1 ms/query within budget "
            "(25.0 ms absolute; 2.44x vs original 2.5 ms)"
        ],
    }


def test_query_planning_comparison_output_is_content_safe(tmp_path: Path) -> None:
    # Privacy invariant: comparison artifacts store only backend IDs, metric
    # values, fingerprints, dataset paths, and case IDs — never raw query
    # text, passages, or evidence payloads. The writer is exercised on fresh
    # synthetic input.
    comparison: dict[str, object] = {
        "schema_version": 3,
        "baseline": "original",
        "decision": "promote_planned",
        "winner": "planned",
        "datasets": {
            "development": _dataset("development", 1.0, 0.7646, 0.8229, 0.0),
            "holdout": _dataset("holdout", 0.5, 0.1995, 0.2530, 3.0),
        },
        "latency": _latency_block(),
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
        "warm_latency_ms_per_query": {
            "development": {
                "original": {"median": 2.5, "p95": 4.2},
                "planned": {"median": 6.1, "p95": 9.8},
            },
            "holdout": {
                "original": {"median": 2.4, "p95": 3.9},
                "planned": {"median": 5.8, "p95": 8.9},
            },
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
    markdown = (tmp_path / "report.md").read_text()
    # retrieval-target terminology, never "holdout hard gates failed"
    assert "targets in top-5" in markdown
    assert "3/6" in markdown
    assert "Non-regression: zero critical retrieval regressions" in markdown
    assert "Warm latency evidence (measured)" in markdown
    assert "Declared budget: 25.0 ms/query absolute, 3.0x original factor" in markdown
    assert "variants/query median 1.0" in markdown
