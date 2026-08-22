"""Chunking candidate comparison and promotion-decision tests."""

import json
from pathlib import Path

from evals.chunking_compare import compare_chunking, write_comparison
from tests.support.paths import REPO_ROOT


def _candidate(
    root: Path, name: str, *, hit5: float, mrr: float, ndcg5: float, missing: int
) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "retrieval-report.json").write_text(
        json.dumps(
            {
                "hard_gates": {"passed": True},
                "metrics": {
                    "retrieval": {
                        "hit_at_1": hit5,
                        "hit_at_3": hit5,
                        "hit_at_5": hit5,
                        "recall_at_5": hit5,
                        "recall_at_10": 1.0,
                        "reciprocal_rank": mrr,
                        "ndcg_at_5": ndcg5,
                        "ndcg_at_10": ndcg5,
                        "duplicate_evidence_rate": 0.0,
                        "missing_critical_evidence": missing,
                    }
                },
            }
        )
    )
    (directory / "chunk-stats.json").write_text(
        json.dumps({"chunk_count": 100, "config_fingerprint": name * 4})
    )
    (directory / "config.json").write_text(json.dumps({"id": name}))


def test_comparison_promotes_only_non_inferior_candidate(tmp_path: Path) -> None:
    _candidate(tmp_path, "legacy", hit5=0.8, mrr=0.6, ndcg5=0.7, missing=1)
    _candidate(tmp_path, "better", hit5=0.9, mrr=0.7, ndcg5=0.8, missing=0)
    _candidate(tmp_path, "worse", hit5=0.9, mrr=0.5, ndcg5=0.9, missing=0)
    report = compare_chunking(tmp_path)
    assert report["decision"] == "promote"
    assert report["winner"] == "better"


def test_comparison_retains_legacy_when_no_candidate_is_non_inferior(tmp_path: Path) -> None:
    _candidate(tmp_path, "legacy", hit5=0.9, mrr=0.8, ndcg5=0.8, missing=0)
    _candidate(tmp_path, "candidate", hit5=0.8, mrr=0.7, ndcg5=0.7, missing=1)
    report = compare_chunking(tmp_path)
    assert report["decision"] == "retain_legacy"
    assert report["winner"] is None
    output = tmp_path / "comparison"
    write_comparison(report, output)
    assert (output / "report.json").is_file()
    assert (output / "report.md").is_file()


def test_comparison_requires_legacy(tmp_path: Path) -> None:
    _candidate(tmp_path, "candidate", hit5=1.0, mrr=1.0, ndcg5=1.0, missing=0)
    try:
        compare_chunking(tmp_path)
    except ValueError as error:
        assert "legacy" in str(error)
    else:
        raise AssertionError("comparison accepted experiments without legacy")


def test_committed_chunking_decision_is_metadata_only() -> None:
    path = REPO_ROOT / "artifacts" / "evals" / "chunking-comparison" / "report.json"
    report = json.loads(path.read_text())
    assert report["decision"] == "retain_legacy"
    assert report["winner"] is None
    assert [candidate["id"] for candidate in report["candidates"]] == [
        "legacy",
        "structured-384",
        "structured-512",
        "structured-768",
    ]
    text = path.read_text()
    assert "/home/" not in text
    assert "query" not in text.casefold()
