"""Benchmark script contract tests: artifact schema, backend validation, committed artifact."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tests.support.corpus import build_synthetic_corpus
from tests.support.paths import REPO_ROOT


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location(
        "benchmark_retrieval", REPO_ROOT / "scripts" / "benchmark_retrieval.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_benchmark(tmp_path: Path) -> dict[str, object]:
    build_synthetic_corpus(tmp_path)
    module = _load_benchmark_module()
    output = tmp_path / "benchmark.json"
    exit_code = module.main(
        [
            "--backend",
            "bm25",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--data-dir",
            str(tmp_path / "data"),
            "--docs-dir",
            str(tmp_path / "docs"),
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    return json.loads(output.read_text())


def test_benchmark_artifact_schema(tmp_path: Path) -> None:
    report = _run_benchmark(tmp_path)
    assert set(report) >= {"config", "environment", "startup", "warm", "summary"}
    config = report["config"]
    assert isinstance(config, dict)
    assert config["backend"] == "bm25"
    assert config["warmup"] == 1
    assert config["runs"] == 2
    queries = config["queries"]
    assert isinstance(queries, list) and queries
    query_ids: set[str] = set()
    for query_entry in queries:
        assert set(query_entry) == {"id", "sha256"}
        assert isinstance(query_entry["id"], str) and query_entry["id"]
        assert len(query_entry["sha256"]) == 64
        query_ids.add(query_entry["id"])
    startup = report["startup"]
    assert isinstance(startup, dict)
    assert startup["corpus_load_seconds"] >= 0
    assert startup["index_build_seconds"] >= 0
    assert startup["total_seconds"] >= 0
    warm = report["warm"]
    assert isinstance(warm, dict)
    assert set(warm) == query_ids
    for query_report in warm.values():
        assert isinstance(query_report, dict)
        assert len(query_report["samples_ms"]) == 2
        assert query_report["min_ms"] >= 0
        assert query_report["median_ms"] >= query_report["min_ms"]
        assert query_report["max_ms"] >= query_report["median_ms"]
    environment = report["environment"]
    assert isinstance(environment, dict)
    assert environment["python"]
    assert environment["platform"]


def test_benchmark_rejects_unknown_backend(tmp_path: Path) -> None:
    module = _load_benchmark_module()
    output = tmp_path / "benchmark.json"
    with pytest.raises(SystemExit):
        module.main(["--backend", "dense", "--output", str(output)])


def test_benchmark_output_contains_no_raw_query_text(tmp_path: Path) -> None:
    # Privacy invariant: raw health-query strings stay inside the executable
    # benchmark script; the artifact stores only stable query IDs plus SHA-256
    # fingerprints. Assert no query text, monograph passage, or evidence
    # payload is embedded.
    module = _load_benchmark_module()
    report = _run_benchmark(tmp_path)
    serialized = json.dumps(report)
    for _query_id, query in module._QUERIES:
        assert query not in serialized
    assert "evidence" not in serialized
    assert "contextualized" not in serialized


def test_committed_benchmark_artifact_validates() -> None:
    artifact = REPO_ROOT / "artifacts" / "benchmarks" / "bm25-index.json"
    assert artifact.is_file(), "committed benchmark artifact is missing"
    report = json.loads(artifact.read_text())
    assert set(report) >= {"config", "environment", "startup", "warm", "summary"}
    assert report["config"]["backend"] == "bm25"
    assert report["startup"]["index_build_seconds"] >= 0
    queries = report["config"]["queries"]
    assert len(report["warm"]) == len(queries)
    for query_entry in queries:
        assert set(query_entry) == {"id", "sha256"}
        assert len(query_entry["sha256"]) == 64
    assert set(report["warm"]) == {entry["id"] for entry in queries}
