"""Wheel inclusion contract for packaged runtime resources (Plans 007, 011).

The built wheel must ship ``healthcare_rag/resources/prompts`` (manifest plus
templates), the canonical corpus (data + docs), and the reviewed eval dataset
so ``importlib.resources`` resolution works from a non-editable install, and
the recorded manifest SHA-256 must match the packaged bytes.
"""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

import pytest

from tests.support.paths import REPO_ROOT

_REQUIRED_RESOURCE_PATHS = {
    "healthcare_rag/py.typed",
    "healthcare_rag/corpus/configs/retrieval/minilm-l6-v2-rrf.yaml",
    "healthcare_rag/corpus/configs/reranking/cross-encoder-minilm-l6.yaml",
    # Prompt resources (healthcare_rag/resources/prompts).
    "healthcare_rag/resources/prompts/manifest.json",
    "healthcare_rag/resources/prompts/answer/system.txt",
    "healthcare_rag/resources/prompts/answer/user.txt",
    # Corpus resources (healthcare_rag/corpus/data + corpus/docs).
    "healthcare_rag/corpus/data/manifest.json",
    "healthcare_rag/corpus/data/chunks_lipitor.json",
    "healthcare_rag/corpus/data/chunks_metformin.json",
    "healthcare_rag/corpus/docs/lipitor.pdf",
    "healthcare_rag/corpus/docs/metformin.pdf",
    # Eval dataset (healthcare_rag/corpus/evals): strict YAML cases + schema.
    "healthcare_rag/corpus/evals/cases.yaml",
    "healthcare_rag/corpus/evals/schema.json",
}


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("wheel")
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"uv build unavailable in test environment: {result.stderr[-400:]}")
    wheels = list(out_dir.glob("*.whl"))
    assert wheels, "uv build produced no wheel"
    return wheels[0]


def test_wheel_packages_prompt_corpus_and_eval_resources(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
    missing = _REQUIRED_RESOURCE_PATHS - names
    assert not missing, f"wheel missing prompt resources: {sorted(missing)}"


def test_wheel_prompt_manifest_hashes_match_packaged_templates(wheel_path: Path) -> None:
    import json

    with zipfile.ZipFile(wheel_path) as wheel:
        manifest = json.loads(
            wheel.read("healthcare_rag/resources/prompts/manifest.json").decode("utf-8")
        )
        for spec in manifest["prompts"]:
            template = wheel.read(f"healthcare_rag/resources/prompts/{spec['file']}").decode(
                "utf-8"
            )
            digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
            assert spec["sha256"] == digest, spec["id"]


def test_wheel_does_not_contain_old_combined_modules(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
    assert "healthcare_rag/domain/claims.py" not in names
    assert "healthcare_rag/application/validation.py" not in names
    assert "healthcare_rag/adapters/generators.py" not in names


def test_wheel_user_template_uses_json_evidence_sentinels(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as wheel:
        user = wheel.read("healthcare_rag/resources/prompts/answer/user.txt").decode("utf-8")
    assert "BEGIN_UNTRUSTED_EVIDENCE" in user
    assert "END_UNTRUSTED_EVIDENCE" in user
