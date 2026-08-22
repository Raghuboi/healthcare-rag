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


def test_query_planning_comparison_output_is_content_safe(tmp_path: Path) -> None:
    # Privacy invariant: comparison artifacts store only backend IDs, metric
    # values, fingerprints, and case IDs — never raw query text, passages, or
    # evidence payloads. The writer is exercised on fresh synthetic input.
    comparison: dict[str, object] = {
        "schema_version": 1,
        "baseline": "original",
        "decision": "retain_original",
        "winner": "original",
        "backends": [
            {
                "backend": "original",
                "hard_gates_passed": True,
                "non_inferior": True,
                "metrics": {
                    "hit_at_5": 0.9375,
                    "reciprocal_rank": 0.6865,
                    "ndcg_at_5": 0.7397,
                    "missing_critical_evidence": 1.0,
                    "duplicate_evidence_rate": 0.0,
                },
                "deltas_vs_original": {},
                "regressed_case_ids": [],
            },
            {
                "backend": "planned",
                "hard_gates_passed": True,
                "non_inferior": True,
                "metrics": {
                    "hit_at_5": 1.0,
                    "reciprocal_rank": 0.7646,
                    "ndcg_at_5": 0.8229,
                    "missing_critical_evidence": 0.0,
                    "duplicate_evidence_rate": 0.0,
                },
                "deltas_vs_original": {},
                "regressed_case_ids": [],
            },
        ],
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": {"original": 2.5, "planned": 4.2},
        "planned_within_original_budget_x2": True,
    }
    write_query_planning_comparison(comparison, runtime, tmp_path)
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert "/home/" not in text
        assert "lipitor" not in text.casefold()
        assert "warfarin" not in text.casefold()
        if path.suffix == ".json":
            keys = _walk_keys(json.loads(text))
            assert "query" not in keys
            assert "text" not in keys
            assert "evidence" not in keys
