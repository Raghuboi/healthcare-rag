"""Runtime-mode wiring, fail-closed startup, and resource ownership."""

from __future__ import annotations

from pathlib import Path

import pytest

import healthcare_rag.bootstrap as bootstrap_module
from healthcare_rag.application.ports import AnswerGenerator
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.generation.contracts import GeneratedAnswer
from healthcare_rag.retrieval.capabilities import CapabilityProbe, CapabilityResolutionError
from healthcare_rag.settings import Settings
from tests.support.corpus import build_synthetic_corpus


class _Retriever:
    def __init__(self) -> None:
        self.closed = False

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        del query, products
        return ()

    def close(self) -> None:
        self.closed = True


class _Generator(AnswerGenerator):
    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        del query, evidence
        raise AssertionError("urgent policy path must not generate")


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    paths = build_synthetic_corpus(tmp_path)
    return Settings.model_validate(
        {"data_dir": paths.data_dir, "docs_dir": paths.docs_dir, **overrides}
    )


def _probe(**overrides: object) -> bootstrap_module._StartupProbe:
    values: dict[str, object] = {
        "embedding_healthy": False,
        "index_compatible": False,
        "external_reranker_configured": False,
        "external_reranker_healthy": False,
        "local_reranker_available": False,
        "provider_generation_configured": False,
    }
    values.update(overrides)
    return bootstrap_module._StartupProbe(
        capabilities=CapabilityProbe.model_validate(values),
        gateway=None,
        expected_object_count=None,
    )


@pytest.mark.asyncio
async def test_auto_starts_without_backends_and_safety_short_circuits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def probe(*args: object, **kwargs: object) -> bootstrap_module._StartupProbe:
        return _probe()

    monkeypatch.setattr(bootstrap_module, "probe_capabilities", probe)
    async with ApplicationRuntime(_settings(tmp_path)) as runtime:
        assert runtime.capability_plan.retrieval == "weaviate-bm25"
        outcome = await runtime.service.answer(
            UserRequest(query="I am having chest pain", correlation_id="test-auto-urgent")
        )
    assert outcome.disposition.value == "urgent_redirect"


@pytest.mark.asyncio
async def test_reference_requires_every_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def probe(*args: object, **kwargs: object) -> bootstrap_module._StartupProbe:
        return _probe()

    monkeypatch.setattr(bootstrap_module, "probe_capabilities", probe)
    runtime = ApplicationRuntime(_settings(tmp_path, app_mode="reference"))
    with pytest.raises(CapabilityResolutionError):
        await runtime.start()


@pytest.mark.asyncio
async def test_reference_uses_one_plan_and_closes_only_owned_retriever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = _Retriever()
    borrowed = _Generator()

    async def probe(*args: object, **kwargs: object) -> bootstrap_module._StartupProbe:
        return bootstrap_module._StartupProbe(
            capabilities=CapabilityProbe(
                embedding_healthy=True,
                index_compatible=True,
                external_reranker_configured=False,
                external_reranker_healthy=False,
                local_reranker_available=True,
                provider_generation_configured=True,
            ),
            gateway=object(),
            expected_object_count=6,
        )

    async def build(*args: object, **kwargs: object) -> _Retriever:
        return retriever

    monkeypatch.setattr(bootstrap_module, "probe_capabilities", probe)
    monkeypatch.setattr(bootstrap_module, "build_weaviate_retriever", build)
    monkeypatch.setattr(bootstrap_module.FlashRankReranker, "prepare", lambda self: None)
    settings = _settings(
        tmp_path,
        app_mode="reference",
        generation_api_key="test-key",
    )
    runtime = ApplicationRuntime(settings, generator=borrowed)
    await runtime.start()
    assert runtime.capability_plan.mode == "reference"
    await runtime.close()
    assert retriever.closed


@pytest.mark.asyncio
async def test_timeout_ladder_fails_before_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    async def probe(*args: object, **kwargs: object) -> bootstrap_module._StartupProbe:
        nonlocal called
        called = True
        return _probe()

    monkeypatch.setattr(bootstrap_module, "probe_capabilities", probe)
    runtime = ApplicationRuntime(_settings(tmp_path, reranker_timeout_seconds=10.0))
    with pytest.raises(ValueError, match="timeout ladder"):
        await runtime.start()
    assert not called
