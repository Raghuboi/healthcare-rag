"""Read-only MCP adapter over one caller-owned application runtime."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import AsyncIterator, Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol

from mcp.server import MCPServer

from healthcare_rag.domain.outcome_envelope import SCHEMA_VERSION, serialize_outcome
from healthcare_rag.domain.outcomes import AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.capabilities import CapabilityPlan

_SERVER_INSTRUCTIONS = (
    "Read-only monograph information assistant for Lipitor, Luxturna, and metformin. "
    "Call ask_monograph and display its disposition, reason, message, and evidence exactly. "
    "Never add diagnosis, dosage, or treatment advice; never store queries."
)


class AnswerService(Protocol):
    async def answer(self, request: UserRequest) -> AssistantOutcome: ...


class RuntimeLike(Protocol):
    @property
    def service(self) -> AnswerService: ...

    @property
    def capability_plan(self) -> CapabilityPlan: ...

    async def start(self) -> None: ...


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
            "capability_plan": runtime.capability_plan.model_dump(mode="json"),
        }

    return server


__all__ = ["RuntimeLike", "create_mcp_server"]
