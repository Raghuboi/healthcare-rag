"""OpenAI-compatible HTTP transport over the application runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from healthcare_rag.app import RuntimeLike
from healthcare_rag.domain.models import ConversationTurn, UserRequest
from healthcare_rag.domain.outcomes import ENVELOPE_SCHEMA_VERSION, Answered, AssistantOutcome
from healthcare_rag.wire import MODEL_ID

if TYPE_CHECKING:
    pass

logger = logging.getLogger("healthcare_rag.http")

#: Prior user/assistant messages consumed per request (each role, at most).
#: Older messages are dropped, so a client can send a long transcript and
#: the transport still forwards a bounded, chronological window.
_PRIOR_TURN_WINDOW = 3


class ChatMessage(BaseModel):
    """One chat message from the wire; only ``role`` and ``content`` matter."""

    model_config = ConfigDict(extra="ignore")

    role: str = Field(min_length=1)
    content: str


class ChatCompletionRequest(BaseModel):
    """The accepted chat-completions request shape (minimal, tolerant)."""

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
    """Provenance references for an answer; raw evidence text never leaves."""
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
    """The non-stream completion object derived only from the trusted outcome."""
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
    """Build the FastAPI app over one runtime."""
    app = FastAPI(
        title="healthcare-rag",
        description="OpenAI-compatible transport for the monograph-grounded assistant",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
    )

    @app.get("/livez")
    async def livez() -> Response:
        """Process liveness: always 200, no external probes."""
        return Response(status_code=200, content="ok")

    @app.get("/healthz")
    async def healthz() -> Response:
        """Return the doctor readiness payload; 200 when ready, else 503."""
        try:
            payload = await asyncio.to_thread(health_payload)
        except Exception as error:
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
        """Run one user turn through the application runtime (stateless)."""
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
    from healthcare_rag.app import ApplicationRuntime
    from healthcare_rag.config import Settings
    from healthcare_rag.diagnostics import build_health_payload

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


def main(argv: list[str] | None = None) -> None:
    """Run the HTTP transport as a process entry point."""
    args = _parser().parse_args(argv)
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
