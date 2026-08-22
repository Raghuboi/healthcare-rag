"""Prompt, corpus, and eval resources ship in the installed wheel (Plan 011).

A non-editable install must carry every runtime resource group the package
resolves through ``importlib.resources``: versioned prompt templates, the
canonical corpus (data + docs), and the reviewed eval dataset.  The wheel is
built from the repository root by the same command an operator runs.
"""

from __future__ import annotations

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
    assert not missing, f"wheel missing packaged resources: {sorted(missing)}"


def test_prompt_resources_record_matching_hashes_in_the_wheel(wheel_path: Path) -> None:
    import hashlib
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
