"""Read-only MCP server contract: schemas, envelopes, zero write surface, fail-closed errors."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from healthcare_rag.adapters.agent.mcp_server import (
    COMPARE_DISABLE_ENV,
    create_mcp_server,
)
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.outcome_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    parse_envelope,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.settings import Settings
from tests.support.fakes import FakeGenerator, FakeRetriever


def _tool_schemas(server: Any) -> dict[str, dict[str, Any]]:
    """Map tool name -> input schema from the server's declared surface."""

    async def _list() -> dict[str, dict[str, Any]]:
        return {tool.name: tool.input_schema for tool in await server.list_tools()}

    return _run(_list())


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _call(server: Any, name: str, arguments: dict[str, Any]) -> CallToolResult:
    result = _run(server.call_tool(name, arguments))
    assert isinstance(result, CallToolResult)
    return result


def _client_call(server: Any, name: str, arguments: dict[str, Any]) -> CallToolResult:
    """Call through the in-memory client, the exact shape a host receives."""

    async def _go() -> CallToolResult:
        async with Client(server) as client:
            result = await client.call_tool(name, arguments)
            assert isinstance(result, CallToolResult)
            return result

    return _run(_go())


def _text(result: CallToolResult) -> str:
    assert not result.is_error
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _error_text(result: CallToolResult) -> str:
    assert result.is_error
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _envelope(result: CallToolResult) -> dict[str, Any]:
    return json.loads(_text(result))


class _FakeRuntime:
    """Minimal RuntimeLike: a fake service with an idempotent start."""

    def __init__(self, service: RagApplicationService) -> None:
        self._service = service
        self.started = 0

    @property
    def service(self) -> RagApplicationService:
        return self._service

    async def start(self) -> None:
        self.started += 1


@pytest.fixture()
def runtime() -> ApplicationRuntime:
    runtime = ApplicationRuntime(
        Settings(
            generator="extractive",
            retrieval_profile="lexical-baseline-v1",
            semantic_safety_enabled=False,
        )
    )
    asyncio.run(runtime.start())
    return runtime


class TestToolSchemas:
    def test_exposes_only_the_three_declared_tools(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        schemas = _tool_schemas(server)
        assert set(schemas) == {"ask_monograph", "health", "compare_retrieval_profiles"}

    def test_ask_monograph_schema(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        schema = _tool_schemas(server)["ask_monograph"]
        assert schema["type"] == "object"
        assert schema["required"] == ["query"]
        properties = schema["properties"]
        assert properties["query"]["type"] == "string"
        assert "retrieval_profile" in properties

    def test_health_schema_has_no_required_params(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        schema = _tool_schemas(server)["health"]
        assert schema.get("required", []) == []

    def test_compare_schema_requires_query(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        schema = _tool_schemas(server)["compare_retrieval_profiles"]
        assert schema["required"] == ["query"]
        assert "profile_ids" in schema["properties"]


class TestAskMonograph:
    def test_answer_returns_valid_envelope(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        payload = _envelope(
            _call(server, "ask_monograph", {"query": "How should Lipitor be stored?"})
        )
        envelope = parse_envelope(payload)
        assert envelope.schema_version == ENVELOPE_SCHEMA_VERSION
        assert envelope.disposition.value == "answer"
        assert envelope.reason.value == "grounded_answer"
        assert len(envelope.evidence) >= 1  # type: ignore[union-attr]
        assert all(item.evidence_id for item in envelope.evidence)  # type: ignore[union-attr]

    def test_accepted_profile_parameter_is_harmless(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _call(
            server,
            "ask_monograph",
            {"query": "How should Lipitor be stored?", "retrieval_profile": "lexical-baseline-v1"},
        )
        envelope = parse_envelope(_envelope(result))
        assert envelope.disposition.value == "answer"

    def test_empty_query_is_a_protocol_error(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(server, "ask_monograph", {"query": ""})
        assert result.is_error

    def test_overlong_query_is_a_protocol_error(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(server, "ask_monograph", {"query": "x" * 4_001})
        assert result.is_error

    def test_unknown_profile_fails_closed(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(
            server,
            "ask_monograph",
            {
                "query": "How should Lipitor be stored?",
                "retrieval_profile": "nonexistent-profile-v9",
            },
        )
        assert result.is_error

    def test_implemented_profiles_are_accepted(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(
            server,
            "ask_monograph",
            {
                "query": "How should Lipitor be stored?",
                "retrieval_profile": "weaviate-hybrid-reranked-v1",
            },
        )
        # Both implemented profiles are accepted; the tool returns an
        # outcome envelope (the runtime fixture is lexical, so the answer
        # path stays hermetic).
        assert not result.is_error
        payload = _envelope(result)
        assert parse_envelope(payload).disposition.value in {
            "answer",
            "clarify",
            "abstain",
            "refuse",
            "urgent_redirect",
        }

    def test_service_failure_still_yields_an_abstain_envelope(self) -> None:
        failing = RagApplicationService(
            SafetyPolicy(),
            FakeRetriever(error=RetrievalUnavailable()),
            FakeGenerator(),
        )
        server = create_mcp_server(_FakeRuntime(failing))
        payload = _envelope(
            _call(
                server,
                "ask_monograph",
                {"query": "What storage instructions are listed for metformin?"},
            )
        )
        envelope = parse_envelope(payload)
        assert envelope.disposition.value == "abstain"
        assert envelope.reason.value == "retrieval_unavailable"
        assert "evidence" not in payload


class TestHealth:
    def test_health_reports_boundary_observable_identity(
        self, runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.adapters.agent import mcp_server as mcp_module

        monkeypatch.setattr(
            mcp_module,
            "_probe_weaviate",
            lambda: {"connected": False, "object_count": None, "note": "weaviate unreachable"},
        )
        server = create_mcp_server(runtime)
        payload = json.loads(_text(_call(server, "health", {})))
        assert payload["status"] == "ok"
        assert payload["schema_version"] == ENVELOPE_SCHEMA_VERSION
        assert payload["application_version"] == "0.2.0"
        assert payload["supported_products"] == [product.value for product in Product]
        assert (
            payload["retrieval_profiles"]["accepted_profile"]
            == "weaviate-hybrid-reranked-v1"
        )
        assert len(payload["retrieval_profiles"]["accepted_fingerprint"]) == 64
        assert payload["weaviate"]["connected"] is False
        assert payload["weaviate"]["object_count"] is None
        assert payload["model"]["status"] == "ready"


class TestCompareRetrievalProfiles:
    def test_lexical_profile_probe_returns_ranks_and_timings(
        self, runtime: ApplicationRuntime
    ) -> None:
        server = create_mcp_server(runtime)
        payload = json.loads(
            _text(_call(server, "compare_retrieval_profiles", {"query": "Lipitor storage"}))
        )
        assert payload["diagnostic_only"] is True
        lexical = payload["profiles"]["lexical-baseline-v1"]
        assert lexical["status"] == "ok"
        assert len(lexical["ranks"]) >= 1
        assert {"rank", "evidence_id", "product", "score"} <= set(lexical["ranks"][0])
        assert "timings_ms" in lexical
        # No medical answer is ever produced by the diagnostic.
        assert "message" not in lexical
        assert "disposition" not in payload

    def test_semantic_profile_probe_returns_ranks_and_timings(
        self, runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.adapters.agent import mcp_server as mcp_module

        async def fake_probe(query: str) -> dict[str, object]:
            del query
            return {
                "status": "ok",
                "profile": "weaviate-hybrid-reranked-v1",
                "fingerprint": "9" * 64,
                "mode": "hybrid",
                "ranks": [
                    {
                        "rank": 1,
                        "evidence_id": "lipitor-evidence-0001",
                        "product": "lipitor",
                        "score": 0.9,
                    }
                ],
                "timings_ms": {"retrieval": 12.3},
            }

        monkeypatch.setattr(mcp_module, "_probe_hybrid", fake_probe)
        server = create_mcp_server(runtime)
        payload = json.loads(
            _text(_call(server, "compare_retrieval_profiles", {"query": "Lipitor storage"}))
        )
        assert payload["diagnostic_only"] is True
        semantic = payload["profiles"]["weaviate-hybrid-reranked-v1"]
        assert semantic["status"] == "ok"
        assert len(semantic["ranks"]) >= 1
        assert "timings_ms" in semantic
        assert "message" not in semantic
        assert "disposition" not in payload

    def test_semantic_profile_fails_closed_when_service_unreachable(
        self, runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.adapters.agent import mcp_server as mcp_module

        async def boom(query: str) -> dict[str, object]:
            del query
            raise RuntimeError("weaviate down")

        monkeypatch.setattr(mcp_module, "_probe_hybrid", boom)
        server = create_mcp_server(runtime)
        payload = json.loads(
            _text(_call(server, "compare_retrieval_profiles", {"query": "Lipitor storage"}))
        )
        semantic = payload["profiles"]["weaviate-hybrid-reranked-v1"]
        assert semantic["status"] == "unavailable"
        assert "unreachable" in semantic["reason"]
        assert "RuntimeError" not in semantic["reason"]

    def test_unknown_profile_is_a_protocol_error(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(
            server,
            "compare_retrieval_profiles",
            {"query": "Lipitor storage", "profile_ids": ["lexical-baseline-v1", "bogus-v1"]},
        )
        assert result.is_error

    def test_empty_profile_list_is_a_protocol_error(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(
            server,
            "compare_retrieval_profiles",
            {"query": "Lipitor storage", "profile_ids": []},
        )
        assert result.is_error

    def test_disabled_by_environment(
        self, runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(COMPARE_DISABLE_ENV, "1")
        server = create_mcp_server(runtime)
        schemas = _tool_schemas(server)
        assert "compare_retrieval_profiles" not in schemas
        assert set(schemas) == {"ask_monograph", "health"}

    def test_explicit_disable_flag(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime, enable_compare_profiles=False)
        assert "compare_retrieval_profiles" not in _tool_schemas(server)


class TestZeroWriteSurface:
    def test_no_resources_no_prompts(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        assert _run(server.list_resources()) == []
        assert _run(server.list_prompts()) == []

    def test_protocol_declares_tools_capability(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)

        async def _check() -> bool:
            async with Client(server) as client:
                # Tools capability is declared; the zero resource/prompt
                # surface is proven by the empty list_resources() and
                # list_prompts() assertions above (the SDK may declare empty
                # capability shells for resources/prompts regardless).
                return client.server_capabilities.tools is not None

        assert _run(_check()) is True

    def test_lifespan_starts_a_borrowed_runtime_and_never_closes_it(self) -> None:
        fake = _FakeRuntime(RagApplicationService(SafetyPolicy(), FakeRetriever(), FakeGenerator()))
        server = create_mcp_server(fake)

        async def _round_trip() -> None:
            async with Client(server) as client:
                result = await client.call_tool(
                    "ask_monograph", {"query": "How should Lipitor be stored?"}
                )
                assert result is not None

        _run(_round_trip())
        assert fake.started >= 1
        # The runtime is borrowed: the server must never close it, and the
        # service remains usable after the MCP session ends.
        outcome = _run(
            fake.service.answer(
                UserRequest(
                    query="How should Lipitor be stored?", correlation_id="test-correlation-1234"
                )
            )
        )
        assert outcome.disposition.value in {"answer", "abstain"}
