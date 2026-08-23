"""Process entry point for the read-only MCP server.

Serves the MCP adapter (:func:`healthcare_rag.adapters.agent.mcp_server.create_mcp_server`)
over stdio (local development, MCP Inspector) or streamable HTTP
(``http://127.0.0.1:8000/mcp`` in the Docker demo). One
:class:`healthcare_rag.bootstrap.ApplicationRuntime` is created here and
closed after the server stops; the server borrows it for its whole lifetime.
"""

from __future__ import annotations

import argparse
import asyncio
import os

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.settings import Settings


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
