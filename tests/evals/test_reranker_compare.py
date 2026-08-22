"""Committed bounded reranker comparison evidence contracts."""

import json

from tests.support.paths import REPO_ROOT


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for child in value.values() for key in _walk_keys(child)}
    if isinstance(value, list):
        return {key for child in value for key in _walk_keys(child)}
    return set()


def test_cross_encoder_is_rejected_from_measured_evidence() -> None:
    root = REPO_ROOT / "artifacts" / "evals" / "reranking" / "cross-encoder-minilm-l6"
    report = json.loads((root / "report.json").read_text())
    assert report["decision"] == "reject"
    assert report["promotable"] is False
    assert report["candidate_metrics"]["hit_at_5"] == 0.9375
    assert report["candidate_metrics"]["missing_critical_evidence"] == 1.0
    assert report["deltas"]["reciprocal_rank"] == -0.03125
    assert report["top1_preservation"] == 8 / 9
    assert report["hard_baseline_pass_regressions"] == []


def test_reranker_artifacts_are_metadata_only() -> None:
    root = REPO_ROOT / "artifacts" / "evals" / "reranking" / "cross-encoder-minilm-l6"
    for path in root.rglob("*.json"):
        payload = json.loads(path.read_text())
        keys = _walk_keys(payload)
        assert "query" not in keys
        assert "text" not in keys
        assert "evidence" not in keys
        assert "/home/" not in path.read_text()
    assert not (REPO_ROOT / "artifacts" / "experiments" / "retrieval" / "index").exists()


def test_reranker_runtime_cost_and_footprint_are_separate() -> None:
    path = (
        REPO_ROOT
        / "artifacts"
        / "evals"
        / "reranking"
        / "cross-encoder-minilm-l6"
        / "runtime-metadata.json"
    )
    runtime = json.loads(path.read_text())
    assert runtime["within_latency_budget"] is False
    assert runtime["model_artifact_bytes"] == 90870598
    assert runtime["model_memory_bytes"] == 90862596
