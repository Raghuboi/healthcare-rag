"""Shared pytest fixtures: the canonical ``evidence`` fixture used by every test
that exercises validated answers. Keep fixtures here, not per test file.
"""

from __future__ import annotations

import pytest

from healthcare_rag.config import Settings
from healthcare_rag.domain.evidence import Evidence
from tests.fixtures import lipitor_evidence

_RUNTIME_ENV = {name.upper() for name in Settings.model_fields} | {
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
}


@pytest.fixture(autouse=True)
def _clean_runtime_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _RUNTIME_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def evidence() -> Evidence:
    return lipitor_evidence()
