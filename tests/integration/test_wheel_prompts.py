import subprocess
import zipfile
from pathlib import Path

import pytest

from tests.fixtures import REPO_ROOT

_REQUIRED_RESOURCE_PATHS = {
    "healthcare_rag/py.typed",
    "healthcare_rag/resources/prompts/manifest.json",
    "healthcare_rag/resources/prompts/answer/system.txt",
    "healthcare_rag/resources/prompts/answer/user.txt",
    "healthcare_rag/data/manifest.json",
    "healthcare_rag/data/chunks/lipitor.json",
    "healthcare_rag/data/chunks/metformin.json",
    "healthcare_rag/data/chunks/luxturna.json",
    "healthcare_rag/data/monographs/lipitor.pdf",
    "healthcare_rag/data/monographs/luxturna.pdf",
    "healthcare_rag/data/monographs/metformin.pdf",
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
    assert result.returncode == 0, result.stderr[-400:]
    wheels = list(out_dir.glob("*.whl"))
    assert wheels, "uv build produced no wheel"
    return wheels[0]


def test_wheel_packages_prompt_and_corpus_but_not_eval(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
    missing = _REQUIRED_RESOURCE_PATHS - names
    assert not missing, f"wheel missing prompt resources: {sorted(missing)}"
    assert not any(
        "evals" in name
        or name
        in {
            "healthcare_rag/retrieval/index.py",
            "healthcare_rag/retrieval/lexical.py",
            "healthcare_rag/retrieval/models.py",
        }
        for name in names
    ), "evaluation code must not be packaged"
