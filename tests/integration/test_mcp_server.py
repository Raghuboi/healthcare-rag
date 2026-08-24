"""Read-only MCP server contract: schemas, envelopes, zero write surface, fail-closed errors."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.outcome_envelope import ENVELOPE_SCHEMA_VERSION, parse_envelope
from healthcare_rag.settings import Settings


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
        assert len(envelope.evidence) >= 1
        assert all(item.evidence_id for item in envelope.evidence)

    def test_empty_query_is_a_protocol_error(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        result = _client_call(server, "ask_monograph", {"query": ""})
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


class TestCompareRetrievalProfiles:
    def test_semantic_profile_probe_returns_ranks_and_timings(
        self, runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from healthcare_rag.adapters.agent import mcp_server as mcp_module

        async def fake_probe(query: str) -> dict[str, object]:
            del query
            return {
                "status": "ok",
                "profile": "weaviate-hybrid-v1",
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
        semantic = payload["profiles"]["weaviate-hybrid-v1"]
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
        semantic = payload["profiles"]["weaviate-hybrid-v1"]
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


class TestZeroWriteSurface:
    def test_no_resources_no_prompts(self, runtime: ApplicationRuntime) -> None:
        server = create_mcp_server(runtime)
        assert _run(server.list_resources()) == []
        assert _run(server.list_prompts()) == []
