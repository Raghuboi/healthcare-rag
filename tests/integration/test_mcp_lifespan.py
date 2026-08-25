"""MCP server lifecycle integration: one runtime per server session, real corpus."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from mcp import Client
from mcp.types import CallToolResult, TextContent

from healthcare_rag.app import ApplicationRuntime
from healthcare_rag.config import Settings
from healthcare_rag.mcp import create_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _full_round_trip() -> dict[str, object]:
    """One runtime for the whole session: tools, then explicit close."""
    async with ApplicationRuntime(Settings()) as runtime:
        server = create_mcp_server(runtime)
        async with Client(server) as client:
            listing = await client.list_tools()
            tools = {tool.name for tool in listing.tools}
            assert tools == {"ask_monograph", "health"}
            result = await client.call_tool(
                "ask_monograph", {"query": "I am having chest pain after taking Lipitor"}
            )
            assert isinstance(result, CallToolResult)
            assert not result.is_error
            content = result.content[0]
            assert isinstance(content, TextContent)
            payload = json.loads(content.text)
            assert payload["disposition"] == "urgent_redirect"
            assert payload["reason"] == "urgent_medical_situation"
            assert "evidence" not in payload
        assert runtime.service is not None
    return payload


def test_mcp_session_over_one_runtime_with_real_corpus() -> None:
    payload = asyncio.run(_full_round_trip())
    assert payload["schema_version"] == "1.0"
