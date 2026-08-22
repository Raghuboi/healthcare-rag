"""Chunking experiment CLI isolation tests (network/model-free roster)."""

import hashlib
import json
import subprocess
from pathlib import Path

from tests.support.paths import REPO_ROOT


def _hashes() -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((REPO_ROOT / "data").glob("*.json"))
    }


def test_list_configs_is_deterministic() -> None:
    command = ["uv", "run", "python", "scripts/run_chunking_experiment.py", "--list-configs"]
    first = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    second = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    payload = json.loads(first.stdout)
    assert [row["id"] for row in payload] == [
        "legacy",
        "structured-384",
        "structured-512",
        "structured-768",
    ]


def test_legacy_candidate_is_isolated_and_evaluated(tmp_path: Path) -> None:
    before = _hashes()
    output = tmp_path / "legacy"
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/run_chunking_experiment.py",
            "--config",
            "configs/chunking/legacy.yaml",
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert before == _hashes()
    assert (output / "manifest.json").is_file()
    assert (output / "chunk-stats.json").is_file()
    assert (output / "retrieval-report.json").is_file()
    stats = json.loads((output / "chunk-stats.json").read_text())
    assert stats["accepted_corpus_unchanged"] is True
    assert stats["chunk_count"] == 173


def test_output_inside_accepted_data_is_rejected() -> None:
    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/run_chunking_experiment.py",
            "--config",
            "configs/chunking/legacy.yaml",
            "--output",
            "data/forbidden-candidate",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "accepted data" in result.stderr
    assert not (REPO_ROOT / "data" / "forbidden-candidate").exists()
