"""Dense-index doctor/build command contracts."""

import json
from pathlib import Path

from healthcare_rag.cli.index_admin import default_retrieval_config, doctor_payload, main
from tests.support.paths import REPO_ROOT


def test_doctor_reports_not_prepared_without_index(tmp_path: Path) -> None:
    config = REPO_ROOT / "configs" / "retrieval" / "minilm-l6-v2-rrf.yaml"
    payload = doctor_payload(config, tmp_path / "missing")
    assert payload["prepared"] is False
    assert payload["files"] == {
        "metadata": False,
        "evidence_ids": False,
        "embeddings": False,
    }


def test_default_retrieval_config_resolves() -> None:
    assert default_retrieval_config().is_file()


def test_doctor_fails_closed_on_malformed_metadata(tmp_path: Path) -> None:
    config = REPO_ROOT / "configs" / "retrieval" / "minilm-l6-v2-rrf.yaml"
    index = tmp_path / "index"
    index.mkdir()
    (index / "metadata.json").write_text("not-json")
    payload = doctor_payload(config, index)
    assert payload["prepared"] is False
    assert payload["metadata_valid"] is False


def test_doctor_json_command_is_content_safe(tmp_path: Path, capsys) -> None:
    config = REPO_ROOT / "configs" / "retrieval" / "minilm-l6-v2-rrf.yaml"
    assert (
        main(
            [
                "doctor",
                "--format",
                "json",
                "--config",
                str(config),
                "--index-dir",
                str(tmp_path / "missing"),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["prepared"] is False
    assert "query" not in payload


def test_committed_dense_decision_is_metadata_only() -> None:
    experiments = REPO_ROOT / "artifacts" / "experiments" / "retrieval"
    report = REPO_ROOT / "artifacts" / "evals" / "retriever-comparison" / "report.json"
    assert not (experiments / "index").exists()
    assert report.is_file()
    text = report.read_text()
    assert "/home/" not in text
    assert "query" not in text.casefold()
