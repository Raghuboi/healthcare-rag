"""Read-only MCP server and its process entry point."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import uuid
from collections.abc import AsyncIterator, Callable
from importlib.metadata import PackageNotFoundError, version

from mcp.server import MCPServer

from healthcare_rag.app import ApplicationRuntime, RuntimeLike
from healthcare_rag.config import Settings
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.models import UserRequest
from healthcare_rag.domain.outcomes import SCHEMA_VERSION, serialize_outcome

_SERVER_INSTRUCTIONS = (
    "Read-only monograph information assistant for Lipitor, Luxturna, and metformin. "
    "Call ask_monograph and display its disposition, reason, message, and evidence exactly. "
    "Never add diagnosis, dosage, or treatment advice; never store queries."
)


def _application_version() -> str:
    try:
        return version("healthcare-rag")
    except PackageNotFoundError:
        return "unknown"


def _runtime_lifespan(
    runtime: RuntimeLike,
) -> Callable[[MCPServer], contextlib.AbstractAsyncContextManager[RuntimeLike]]:
    """Start one borrowed runtime per MCP session; the process owns closing it."""

    @contextlib.asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[RuntimeLike]:
        await runtime.start()
        yield runtime

    return _lifespan


def create_mcp_server(runtime: RuntimeLike) -> MCPServer:
    """Expose two read-only tools and no resources, prompts, writes, or sampling."""
    server = MCPServer(
        "healthcare-rag",
        instructions=_SERVER_INSTRUCTIONS,
        lifespan=_runtime_lifespan(runtime),
    )

    @server.tool()
    async def ask_monograph(query: str) -> dict[str, object]:
        """Return one final outcome envelope for a shipped product monograph."""
        outcome = await runtime.service.answer(
            UserRequest(query=query, correlation_id=f"mcp-{uuid.uuid4().hex[:12]}")
        )
        return serialize_outcome(outcome).model_dump(mode="json")

    @server.tool()
    async def health() -> dict[str, object]:
        """Return the exact startup-resolved plan and content-free service identity."""
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "application_version": _application_version(),
            "supported_products": [product.value for product in Product],
            "capability_plan": runtime.capability_plan.to_dict(),
        }

    return server


def _parser() -> argparse.ArgumentParser:
    """Build the transport parser; every option falls back to an env variable."""
    parser = argparse.ArgumentParser(
        description="Read-only MCP server for the monograph information assistant"
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
        help="Transport (default: stdio; streamable-http for the Docker demo)",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_HOST", "127.0.0.1"),
        help="Bind host for streamable HTTP (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MCP_PORT", "8000")),
        help="Bind port for streamable HTTP (default: 8000)",
    )
    parser.add_argument(
        "--path",
        default=os.environ.get("MCP_PATH", "/mcp"),
        help="Streamable HTTP endpoint path (default: /mcp)",
    )
    return parser


async def _serve(args: argparse.Namespace) -> None:
    """Run one runtime for the whole server session, then close it."""
    async with ApplicationRuntime(Settings()) as runtime:
        server = create_mcp_server(runtime)
        if args.transport == "stdio":
            await server.run_stdio_async()
        else:
            await server.run_streamable_http_async(
                host=args.host, port=args.port, streamable_http_path=args.path
            )


def main() -> None:
    """Run the MCP server until the transport ends (blocking entry point)."""
    args = _parser().parse_args()
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
