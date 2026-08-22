"""Committed retriever comparison evidence contracts."""

import json

from tests.support.paths import REPO_ROOT


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _walk_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _walk_keys(item)}
    return set()


def test_retriever_comparison_retains_bm25_on_blocking_regressions() -> None:
    root = REPO_ROOT / "artifacts" / "evals" / "retriever-comparison"
    report = json.loads((root / "report.json").read_text())
    assert report["decision"] == "retain_bm25"
    assert report["winner"] == "bm25"
    assert [row["backend"] for row in report["backends"]] == ["bm25", "dense", "rrf"]
    rrf = report["backends"][2]
    assert rrf["hard_gates_passed"] is False
    assert rrf["regressed_case_ids"] == [
        "retrieval-lipitor-contraindication-001",
        "retrieval-metformin-contraindication-001",
    ]


def test_retriever_artifacts_are_content_safe() -> None:
    root = REPO_ROOT / "artifacts" / "evals" / "retriever-comparison"
    for path in root.rglob("*.json"):
        payload = json.loads(path.read_text())
        keys = _walk_keys(payload)
        assert "query" not in keys
        assert "text" not in keys
        assert "evidence" not in keys
        assert "/home/" not in path.read_text()


def test_runtime_cost_is_recorded_separately() -> None:
    path = REPO_ROOT / "artifacts" / "evals" / "retriever-comparison" / "runtime-metadata.json"
    runtime = json.loads(path.read_text())
    assert runtime["dense_artifact_bytes"] == 271860
    assert runtime["rrf_within_budget"] is True
    assert set(runtime["mean_milliseconds_per_retrieval_case"]) == {"bm25", "dense", "rrf"}
