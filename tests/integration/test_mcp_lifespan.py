"""MCP server lifecycle integration: one runtime per server session, real corpus."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.cli.mcp import _parser
from healthcare_rag.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _full_round_trip() -> dict[str, object]:
    """One runtime for the whole session: tools, then explicit close."""
    async with ApplicationRuntime(
        Settings(
            generator="extractive",
            retrieval_profile="lexical-baseline-v1",
            semantic_safety_enabled=False,
        )
    ) as runtime:
        server = create_mcp_server(runtime)
        async with Client(server) as client:
            listing = await client.list_tools()
            tools = {tool.name for tool in listing.tools}
            assert tools == {
                "ask_monograph",
                "health",
                "compare_retrieval_profiles",
            }
            result = await client.call_tool(
                "ask_monograph", {"query": "What storage instructions are listed for metformin?"}
            )
            assert isinstance(result, CallToolResult)
            assert not result.is_error
            content = result.content[0]
            assert isinstance(content, TextContent)
            payload = json.loads(content.text)
            assert payload["disposition"] == "answer"
            assert payload["reason"] == "grounded_answer"
            assert payload["evidence"]
        # The runtime closes exactly once with the owning context; the server
        # never closed it (borrowed), so it is still usable inside the block.
        assert runtime.service is not None
    return payload


def test_mcp_session_over_one_runtime_with_real_corpus() -> None:
    payload = asyncio.run(_full_round_trip())
    assert payload["schema_version"] == "1.0"


def test_runtime_is_closed_after_server_session() -> None:
    async def _run() -> None:
        runtime = ApplicationRuntime(
            Settings(
                generator="extractive",
                retrieval_profile="lexical-baseline-v1",
                semantic_safety_enabled=False,
            )
        )
        async with runtime:
            server = create_mcp_server(runtime)
            async with Client(server) as client:
                await client.call_tool("health", {})
        # The owning context closed the runtime; the service boundary must
        # refuse further use (the server borrowed it, never closed it).
        with pytest.raises(RuntimeError, match="has not been started"):
            _ = runtime.service

    asyncio.run(_run())


class TestCliMcpParser:
    def test_defaults_to_stdio_localhost(self) -> None:
        args = _parser().parse_args([])
        assert args.transport == "stdio"
        assert args.host == "127.0.0.1"
        assert args.port == 8000
        assert args.path == "/mcp"

    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MCP_TRANSPORT", "streamable-http")
        monkeypatch.setenv("MCP_HOST", "0.0.0.0")
        monkeypatch.setenv("MCP_PORT", "9000")
        monkeypatch.setenv("MCP_PATH", "/mcp/v1")
        args = _parser().parse_args([])
        assert args.transport == "streamable-http"
        assert args.host == "0.0.0.0"
        assert args.port == 9000
        assert args.path == "/mcp/v1"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="stdio subprocess smoke is POSIX-oriented and covered on Linux/macOS",
)
def test_console_script_stdio_starts_and_exits_on_eof() -> None:
    """The packaged entry point serves stdio and shuts down cleanly on EOF."""
    env = dict(os.environ)
    env.pop("MCP_TRANSPORT", None)
    completed = subprocess.run(
        ["uv", "run", "healthcare-rag-mcp", "--transport", "stdio"],
        input=b"",
        capture_output=True,
        timeout=60,
        cwd=REPO_ROOT,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr.decode()[-500:]
