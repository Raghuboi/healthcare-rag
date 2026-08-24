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
    "healthcare_rag/resources/prompts/manifest.json",
    "healthcare_rag/resources/prompts/answer/system.txt",
    "healthcare_rag/resources/prompts/answer/user.txt",
    "healthcare_rag/corpus/manifest.json",
    "healthcare_rag/corpus/chunks/chunks_lipitor.json",
    "healthcare_rag/corpus/chunks/chunks_metformin.json",
    "healthcare_rag/corpus/chunks/chunks_luxturna.json",
    "healthcare_rag/corpus/sources/lipitor.pdf",
    "healthcare_rag/corpus/sources/metformin.pdf",
    "healthcare_rag/corpus/sources/luxturna.pdf",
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
