"""Process entry point for the OpenAI-compatible HTTP transport.

Serves the thin OpenAI-compatible transport
(:func:`healthcare_rag.adapters.agent.http_server.create_app`) on loopback
only (``127.0.0.1:8081`` by default; ``HTTP_HOST``/``HTTP_PORT`` override).
One :class:`healthcare_rag.bootstrap.ApplicationRuntime` is created here —
the composition root — and closed after the server stops; the adapter
borrows it for its whole lifetime and never imports settings/bootstrap
itself. The ``/healthz`` payload is wired to the same serializer behind
``healthcare-rag doctor`` (:func:`healthcare_rag.cli.health.build_health_payload`).
"""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence

import uvicorn

from healthcare_rag.adapters.agent.http_server import create_app
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.cli.health import build_health_payload
from healthcare_rag.settings import Settings


def _parser() -> argparse.ArgumentParser:
    """Build the transport parser; every option falls back to an env variable."""
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible HTTP transport for the monograph information assistant"
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HTTP_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1; loopback only)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("HTTP_PORT", "8081")),
        help="Bind port (default: 8081)",
    )
    return parser


async def _serve(args: argparse.Namespace) -> None:
    """Run one runtime for the whole server session, then close it."""
    settings = Settings()
    async with ApplicationRuntime(settings) as runtime:
        app = create_app(
            runtime,
            health_payload=lambda: build_health_payload(settings).model_dump(mode="json"),
        )
        config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        await server.serve()


def main(argv: Sequence[str] | None = None) -> None:
    """Run the HTTP transport until interrupted (blocking entry point)."""
    args = _parser().parse_args(argv)
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
