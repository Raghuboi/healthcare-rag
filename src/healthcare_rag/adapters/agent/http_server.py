"""Thin OpenAI-compatible application transport (inbound HTTP adapter).

The transport exposes the one product runtime over four minimal routes:

- ``GET /livez`` — process liveness only: always 200 while the server is
  up; performs NO external probes (the compose liveness check uses this).
- ``GET /healthz`` — the same versioned readiness payload as
  ``healthcare-rag doctor`` (the payload builder is injected by the
  composition root; this adapter never imports settings, bootstrap, or the
  CLI). Returns 200 when top-level ``ready`` is true, 503 otherwise. The
  payload builder runs in a worker thread so its bounded dependency probes
  never block the async server loop.
- ``GET /v1/models`` — one stable model id
  (:data:`MODEL_ID`), never a dynamic catalog.
- ``POST /v1/chat/completions`` — stateless: no server-side memory, no
  session, no chat history. System messages are ignored as authority
  (healthcare policy wins); the user request runs through the SAME
  application runtime as the CLI and the MCP server (no duplicated
  safety/retrieval/generation logic); assistant content derives ONLY from
  the typed trusted outcome. Non-answer disposition + reason are visible in
  the response, and answer sources carry references (evidence id, product,
  revision, pages) without raw evidence text. ``stream: true`` is served by
  a token-less SSE wrapper that emits the full content in one chunk.

Errors are content-safe: request problems return a JSON ``error`` object
with a fixed message (never echoing user content), and unexpected defects
return one generic 500 — the exception type is logged, never serialized.

Like the MCP adapter, this module never constructs a runtime: it receives a
caller-owned runtime (the composition root's :class:`ApplicationRuntime`)
and a health-payload callable, so tests substitute fakes freely.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from healthcare_rag.domain.outcome_envelope import ENVELOPE_SCHEMA_VERSION
from healthcare_rag.domain.outcomes import Answered, AssistantOutcome
from healthcare_rag.domain.requests import ConversationTurn, UserRequest

logger = logging.getLogger("healthcare_rag.adapters.agent.http")

#: The single stable public model id served by this transport. It names the
#: monograph-grounded assistant (the application runtime behind it), not a
#: provider checkpoint; there is deliberately exactly one id. This is the
#: app-facing identity accepted by ``/v1/chat/completions`` and listed by
#: ``/v1/models`` — it is distinct from the configured provider generation
#: model (``GENERATION_MODEL``), which never appears on this wire.
MODEL_ID = "healthcare-rag-v1"

#: Prior user/assistant messages consumed per request (each role, at most).
#: Older messages are dropped, so a client can send a long transcript and
#: the transport still forwards a bounded, chronological window.
_PRIOR_TURN_WINDOW = 3


class AnswerService(Protocol):
    """The single application entry the transport calls.

    ``RagApplicationService`` satisfies this structurally; the adapter
    deliberately does not import the application service module (architecture
    contracts), so tests can substitute a fake.
    """

    async def answer(self, request: UserRequest) -> AssistantOutcome: ...


class RuntimeLike(Protocol):
    """The minimal runtime surface the transport needs.

    :class:`healthcare_rag.bootstrap.ApplicationRuntime` satisfies this
    structurally; the adapter deliberately never imports the composition
    root or settings (architecture contracts), so tests can substitute a
    fake. ``start`` is exposed for parity with the MCP adapter's protocol
    but the composition root owns the lifecycle.
    """

    @property
    def service(self) -> AnswerService: ...

    async def start(self) -> None: ...


class ChatMessage(BaseModel):
    """One chat message from the wire; only ``role`` and ``content`` matter.

    Content-part arrays and other provider extensions are ignored
    (``extra="ignore"``) so mainstream OpenAI clients work unchanged.
    """

    model_config = ConfigDict(extra="ignore")

    role: str = Field(min_length=1)
    content: str


class ChatCompletionRequest(BaseModel):
    """The accepted chat-completions request shape (minimal, tolerant).

    ``model`` defaults to :data:`MODEL_ID` for curl convenience and is
    otherwise validated strictly; unknown fields (temperature, max_tokens,
    tools, ...) are ignored — the transport is deliberately stateless and
    policy-driven, so generation options have no effect.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = MODEL_ID
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


class _ClientError(Exception):
    """A content-safe request error mapped to a JSON error response."""

    def __init__(self, status_code: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code


def _error_payload(message: str, code: str, param: str | None = None) -> dict[str, object]:
    """One content-safe error object (never echoes user content)."""
    error: dict[str, object] = {
        "message": message,
        "type": "invalid_request_error" if code != "internal_error" else "server_error",
        "param": param,
        "code": code,
    }
    return {"error": error}


def _source_pointers(outcome: AssistantOutcome) -> list[dict[str, object]]:
    """Provenance references for an answer; raw evidence text never leaves.

    Mirrors the outcome-envelope evidence pointers (id, product, revision,
    pages) so the HTTP face exposes exactly the same references as the CLI
    and MCP faces — without any chunk text.
    """
    if not isinstance(outcome, Answered):
        return []
    return [
        {
            "evidence_id": item.evidence_id,
            "product": item.product.value,
            "source_revision": item.source_revision,
            "pages": list(item.page_numbers),
        }
        for item in outcome.evidence
    ]


def _completion_payload(outcome: AssistantOutcome) -> dict[str, object]:
    """The non-stream completion object derived only from the trusted outcome.

    ``choices[0].message.content`` is the outcome's final message; the
    disposition and reason are visible at the top level so non-answer
    outcomes (refuse / abstain / clarify / urgent_redirect) are never
    mistaken for answers by a caller that only reads content.
    """
    payload: dict[str, object] = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": outcome.message},
                "finish_reason": "stop",
            }
        ],
        "disposition": outcome.disposition.value,
        "reason": outcome.reason.value,
        "schema_version": ENVELOPE_SCHEMA_VERSION,
    }
    sources = _source_pointers(outcome)
    if sources:
        payload["sources"] = sources
    return payload


def _completion_chunks(
    outcome: AssistantOutcome, completion_id: str, created: int
) -> tuple[dict[str, object], dict[str, object]]:
    """The two token-less SSE chunks: full content, then the finish marker."""
    base: dict[str, object] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_ID,
        "disposition": outcome.disposition.value,
        "reason": outcome.reason.value,
    }
    content_chunk = {
        **base,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": outcome.message},
                "finish_reason": None,
            }
        ],
    }
    done_chunk = {
        **base,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return content_chunk, done_chunk


async def _sse_stream(
    outcome: AssistantOutcome, completion_id: str, created: int
) -> AsyncIterator[str]:
    """Yield the SSE wire: one content chunk, one finish chunk, then done."""
    content_chunk, done_chunk = _completion_chunks(outcome, completion_id, created)
    yield f"data: {json.dumps(content_chunk)}\n\n"
    yield f"data: {json.dumps(done_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(runtime: RuntimeLike, *, health_payload: Callable[[], dict[str, object]]) -> FastAPI:
    """Build the OpenAI-compatible transport over a caller-owned runtime.

    Args:
        runtime: the started (or startable) application runtime backing
            every chat completion; borrowed, never closed by the app.
        health_payload: composition-root-owned health serializer (the same
            builder behind ``healthcare-rag doctor``); the adapter never
            imports settings or the CLI.
    """
    app = FastAPI(
        title="healthcare-rag",
        description="OpenAI-compatible transport for the monograph-grounded assistant",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
    )

    @app.get("/livez")
    async def livez() -> Response:
        """Process liveness: always 200, no external probes.

        Used by the compose liveness healthcheck; dependency-aware
        readiness lives on ``/healthz`` (and in the doctor payload that
        ``demo-ready`` gates on).
        """
        return Response(status_code=200, content="ok")

    @app.get("/healthz")
    async def healthz() -> Response:
        """Return the doctor readiness payload; 200 when ready, else 503.

        The payload builder performs bounded, fail-soft dependency probes,
        so it runs in a worker thread: a slow dependency must never block
        the async server loop or delay chat requests.
        """
        try:
            payload = await asyncio.to_thread(health_payload)
        except Exception as error:
            # Unexpected defects never escape the boundary: log the type
            # only, return one generic content-safe 500.
            logger.error("unexpected_http_failure error_type=%s", type(error).__name__)
            return JSONResponse(
                _error_payload("internal server error; no response was produced", "internal_error"),
                status_code=500,
            )
        ready = payload.get("ready") is True
        return JSONResponse(payload, status_code=200 if ready else 503)

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        """List the one stable model id served by this transport."""
        return {
            "object": "list",
            "data": [
                {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "healthcare-rag"}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Response:
        """Run one user turn through the application runtime (stateless).

        Prior user/assistant messages before the last user message are
        consumed per-request as a bounded, chronological window (at most
        :data:`_PRIOR_TURN_WINDOW` per role); system messages are ignored as
        authority. Nothing is retained server-side between requests.
        """
        if request.model != MODEL_ID:
            raise _ClientError(
                status_code=404,
                message=f"the model {request.model!r} does not exist",
                code="model_not_found",
            )
        user_messages = [message for message in request.messages if message.role == "user"]
        if not user_messages:
            raise _ClientError(
                status_code=400,
                message="a user message is required; system messages are not authority",
                code="missing_user_message",
            )
        last_user_index = max(
            index for index, message in enumerate(request.messages) if message.role == "user"
        )
        query = request.messages[last_user_index].content
        prior_messages = request.messages[:last_user_index]
        user_prior = [message for message in prior_messages if message.role == "user"][
            -_PRIOR_TURN_WINDOW:
        ]
        assistant_prior = [message for message in prior_messages if message.role == "assistant"][
            -_PRIOR_TURN_WINDOW:
        ]
        kept = {id(message) for message in (*user_prior, *assistant_prior)}
        try:
            prior_turns = tuple(
                ConversationTurn(
                    # Only kept messages are user or assistant (system never kept).
                    role="user" if message.role == "user" else "assistant",
                    text=message.content,
                )
                for message in prior_messages
                if id(message) in kept
            )
            user_request = UserRequest(
                query=query,
                correlation_id=f"http-{uuid.uuid4().hex[:12]}",
                prior_turns=prior_turns,
            )
        except ValidationError:
            raise _ClientError(
                status_code=400,
                message="invalid request content",
                code="invalid_request",
            ) from None
        try:
            outcome = await runtime.service.answer(user_request)
        except Exception as error:
            # Unexpected defects never escape the boundary: log the type
            # only, return one generic content-safe 500 (the application
            # itself fails closed to typed outcomes, so this is only for
            # true defects).
            logger.error("unexpected_http_failure error_type=%s", type(error).__name__)
            return JSONResponse(
                _error_payload("internal server error; no response was produced", "internal_error"),
                status_code=500,
            )
        if request.stream:
            completion_id = f"chatcmpl-{uuid.uuid4().hex}"
            created = int(time.time())
            return StreamingResponse(
                _sse_stream(outcome, completion_id, created),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(_completion_payload(outcome))

    @app.exception_handler(_ClientError)
    async def _client_error_handler(_request: Request, error: _ClientError) -> JSONResponse:
        """Map a content-safe request error to its JSON error response."""
        return JSONResponse(
            _error_payload(error.message, error.code),
            status_code=error.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        """Malformed bodies get a fixed, content-safe 400 (no input echo)."""
        return JSONResponse(
            _error_payload("invalid request body", "invalid_request"),
            status_code=400,
        )

    return app
