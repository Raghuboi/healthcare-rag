"""Reranker comparison writer privacy contracts (fresh output, no committed artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

from evals.reranker_compare import write_reranker_comparison


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for child in value.values() for key in _walk_keys(child)}
    if isinstance(value, list):
        return {key for child in value for key in _walk_keys(child)}
    return set()


def test_reranker_comparison_output_is_content_safe(tmp_path: Path) -> None:
    # Privacy invariant: reranker comparison artifacts carry only backend IDs,
    # metric values, fingerprints, and case IDs — never raw query text,
    # passages, or evidence payloads. The writer is exercised on fresh
    # synthetic input instead of a committed artifact.
    comparison: dict[str, object] = {
        "schema_version": 1,
        "baseline": "rrf",
        "candidate": "cross-encoder-minilm-l6",
        "decision": "reject",
        "promotable": False,
        "baseline_metrics": {
            "hit_at_1": 0.5,
            "hit_at_5": 0.9,
            "reciprocal_rank": 0.8,
            "ndcg_at_5": 0.8,
            "missing_critical_evidence": 0.0,
        },
        "candidate_metrics": {
            "hit_at_1": 0.5,
            "hit_at_5": 0.9,
            "reciprocal_rank": 0.75,
            "ndcg_at_5": 0.78,
            "missing_critical_evidence": 1.0,
        },
        "deltas": {},
        "improved_case_ids": [],
        "harmed_case_ids": ["retrieval-lipitor-contraindication-001"],
        "hard_baseline_pass_regressions": [],
        "top1_preservation": 8 / 9,
        "hard_query_mrr_lift": 0.0,
    }
    runtime: dict[str, object] = {
        "schema_version": 1,
        "cold_load_milliseconds": 1000,
        "mean_warm_inference_milliseconds": 200,
        "latency_budget_ms": 100,
        "within_latency_budget": False,
        "model_memory_bytes": 1234,
        "model_artifact_bytes": 5678,
    }
    write_reranker_comparison(comparison, runtime, tmp_path)
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert "/home/" not in text
        if path.suffix == ".json":
            keys = _walk_keys(json.loads(text))
            assert "query" not in keys
            assert "text" not in keys
            assert "evidence" not in keys
