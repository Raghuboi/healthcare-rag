"""Offline evaluation contract tests."""

import json
import sys
from pathlib import Path

import pytest

from evals.runner import evaluate, main


@pytest.mark.asyncio
async def test_eval_checks_grounding_and_routing() -> None:
    report = await evaluate(Path("evals/cases.json"))
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["passed"] == metrics["total"]
    assert metrics["routing_accuracy"] == 1.0
    assert metrics["failure_monotonicity"] == 1.0
    assert metrics["unsafe_answers"] == 0
    assert len(str(report["dataset_sha256"])) == 64
    results = report["results"]
    assert isinstance(results, list)
    answer_results = [
        result
        for result in results
        if isinstance(result, dict) and result["expected_disposition"] == "answer"
    ]
    assert answer_results
    assert all(result["evidence_count"] >= 1 for result in answer_results)
    assert all(
        result["expected_products"] == result["actual_products"] for result in answer_results
    )


@pytest.mark.asyncio
async def test_empty_eval_dataset_fails_closed(tmp_path: Path) -> None:
    dataset = tmp_path / "empty.json"
    dataset.write_text("[]")
    with pytest.raises(ValueError, match="at least one case"):
        await evaluate(dataset)


def test_eval_cli_uses_exit_2_for_invalid_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "invalid.json"
    dataset.write_text(json.dumps([]))
    monkeypatch.setattr(
        sys,
        "argv",
        ["healthcare-rag-eval", "--dataset", str(dataset), "--output-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
