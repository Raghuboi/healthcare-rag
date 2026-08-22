"""Retriever comparison writer privacy contracts (fresh output, no committed artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

from evals.retriever_compare import write_retriever_comparison


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _walk_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _walk_keys(item)}
    return set()


def test_retriever_comparison_output_is_content_safe(tmp_path: Path) -> None:
    # Privacy invariant: comparison artifacts store only backend IDs, metric
    # values, fingerprints, and case IDs — never raw query text, passages, or
    # evidence payloads. The writer is exercised on fresh synthetic input
    # instead of a committed artifact.
    comparison: dict[str, object] = {
        "schema_version": 1,
        "baseline": "bm25",
        "decision": "retain_bm25",
        "winner": "bm25",
        "backends": [
            {
                "backend": "bm25",
                "hard_gates_passed": True,
                "non_inferior": True,
                "metrics": {
                    "hit_at_5": 0.9,
                    "reciprocal_rank": 0.8,
                    "ndcg_at_5": 0.8,
                    "missing_critical_evidence": 0.0,
                    "duplicate_evidence_rate": 0.0,
                },
                "deltas_vs_bm25": {},
                "regressed_case_ids": [],
            },
            {
                "backend": "dense",
                "hard_gates_passed": True,
                "non_inferior": False,
                "metrics": {
                    "hit_at_5": 0.85,
                    "reciprocal_rank": 0.75,
                    "ndcg_at_5": 0.75,
                    "missing_critical_evidence": 0.0,
                    "duplicate_evidence_rate": 0.0,
                },
                "deltas_vs_bm25": {},
                "regressed_case_ids": ["retrieval-lipitor-contraindication-001"],
            },
        ],
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "mean_milliseconds_per_retrieval_case": {"bm25": 1.0, "dense": 2.0},
        "latency_budget_ms": 100,
        "rrf_within_budget": True,
        "dense_artifact_bytes": 1234,
    }
    write_retriever_comparison(comparison, runtime, tmp_path)
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert "/home/" not in text
        if path.suffix == ".json":
            keys = _walk_keys(json.loads(text))
            assert "query" not in keys
            assert "text" not in keys
            assert "evidence" not in keys
