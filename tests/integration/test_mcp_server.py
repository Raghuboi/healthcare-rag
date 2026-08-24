"""MCP contract: two read-only tools and the final outcome envelope."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.types import CallToolResult, Prompt, Resource, TextContent, Tool

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import LocalBM25Retriever, load_local_corpus
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.outcome_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    AnsweredEnvelope,
    parse_envelope,
)
from healthcare_rag.retrieval.capabilities import (
    CapabilityPlan,
    CapabilityProbe,
    resolve_capability_plan,
)
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.settings import Settings


def _text(result: CallToolResult) -> str:
    assert not result.is_error
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _call(server: MCPServer, name: str, arguments: dict[str, object]) -> CallToolResult:
    async def call() -> CallToolResult:
        result = await server.call_tool(name, arguments)
        assert isinstance(result, CallToolResult)
        return result

    return asyncio.run(call())


def _tools(server: MCPServer) -> list[Tool]:
    async def listed() -> list[Tool]:
        return await server.list_tools()

    return asyncio.run(listed())


def _resources(server: MCPServer) -> list[Resource]:
    async def listed() -> list[Resource]:
        return await server.list_resources()

    return asyncio.run(listed())


def _prompts(server: MCPServer) -> list[Prompt]:
    async def listed() -> list[Prompt]:
        return await server.list_prompts()

    return asyncio.run(listed())


class _Runtime:
    def __init__(self, service: RagApplicationService, plan: CapabilityPlan) -> None:
        self._service = service
        self._plan = plan
        self.started = 0

    @property
    def service(self) -> RagApplicationService:
        return self._service

    @property
    def capability_plan(self) -> CapabilityPlan:
        return self._plan

    async def start(self) -> None:
        self.started += 1


@pytest.fixture()
def runtime() -> _Runtime:
    settings = Settings()
    corpus = load_local_corpus(settings.data_dir, settings.docs_dir)
    service = RagApplicationService(
        SafetyPolicy(),
        LocalBM25Retriever(corpus, limit=settings.retrieval_limit),
        ExtractiveAnswerGenerator(),
    )
    plan = resolve_capability_plan(
        CapabilityProbe(
            embedding_healthy=False,
            index_compatible=False,
            external_reranker_configured=False,
            external_reranker_healthy=False,
            local_reranker_available=False,
            provider_generation_configured=False,
        ),
        mode="auto",
    )
    return _Runtime(service, plan)


def test_tool_surface_and_ask_schema(runtime: _Runtime) -> None:
    server = create_mcp_server(runtime)
    tools = {tool.name: tool.input_schema for tool in _tools(server)}
    assert set(tools) == {"ask_monograph", "health"}
    assert tools["ask_monograph"]["required"] == ["query"]
    assert set(tools["ask_monograph"]["properties"]) == {"query"}


def test_answer_returns_the_final_envelope(runtime: _Runtime) -> None:
    server = create_mcp_server(runtime)
    result = _call(server, "ask_monograph", {"query": "How should Lipitor be stored?"})
    envelope = parse_envelope(json.loads(_text(result)))
    assert envelope.schema_version == ENVELOPE_SCHEMA_VERSION
    assert isinstance(envelope, AnsweredEnvelope)
    assert envelope.evidence


def test_invalid_query_is_a_protocol_error(runtime: _Runtime) -> None:
    server = create_mcp_server(runtime)

    async def _call() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool("ask_monograph", {"query": ""})

    assert asyncio.run(_call()).is_error


def test_health_reports_the_resolved_plan(runtime: _Runtime) -> None:
    server = create_mcp_server(runtime)
    payload = json.loads(_text(_call(server, "health", {})))
    assert payload["status"] == "ok"
    assert payload["capability_plan"] == runtime.capability_plan.model_dump(mode="json")
    assert payload["supported_products"] == ["lipitor", "metformin", "luxturna"]


def test_zero_write_surface(runtime: _Runtime) -> None:
    server = create_mcp_server(runtime)
    assert _resources(server) == []
    assert _prompts(server) == []
