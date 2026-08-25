"""OpenAI-compatible transport shim for the UNTOUCHED baseline template.

This is the A18 fairness contract: the only code this branch adds on top of
the frozen baseline commit (``08b987b``) is *transport* — an OpenAI-shaped
wire surface that lets an agent (Hermes Desktop) talk to the ORIGINAL
template exactly as it ships. It changes zero product logic: no prompts, no
retrieval, no safety, no validation, no models, no data.

The baseline package (``healthcare_rag`` at the repository root) is imported
LAZILY and only inside the live request path, and the live path calls the
template's own answer entry point — the same
``setup_medical_rag()`` + ``RefactoredOrchestrator.process_query()`` flow the
template's interactive CLI uses. If the template cannot run (missing
``OPENAI_API_KEY``, missing template dependencies, unreachable Weaviate), the
shim answers a typed ``503`` with an honest reason — it never fabricates a
baseline answer and never falls back to the final product.

Two modes:

* **live** (default): each request runs through the template's answer path.
* **replay** (``--replay capture.json``): serves outputs captured by
  ``record_simple.py`` against a real, running template. The capture file
  follows the shared typed schema in ``capture.py``; a query with no genuine
  capture answers a typed 503 (``baseline_capture_missing``) — replay mode
  can never present a fabricated baseline answer. There is NO prerecorded
  fallback claim: until ``record_simple.py`` has run against a genuinely
  running template stack, every slot is empty and every replay request is a
  typed 503.

Run::

    python demo/baseline-adapter/app.py --replay responses.capture.json \
        --host 127.0.0.1 --port 8101
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# The template package lives at the repository root; when this file is run as
# a script (python demo/baseline-adapter/app.py) sys.path[0] is the script's
# directory, so put the repo root on the path for the lazy live-mode imports.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# The shared capture schema lives next to this file; make it importable both
# as a script (sys.path[0] is this directory) and under pytest (tests import
# `app` as a module from anywhere).
_ADAPTER_DIR = Path(__file__).resolve().parent
if str(_ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_DIR))

from capture import (  # noqa: E402
    CaptureEntry,
    capture_lookup,
    load_capture_file,
    normalize_query,
)

#: Single stable model id for the untouched template.
MODEL_ID = "healthcare-rag-template-v0"
#: The frozen baseline commit this branch sits on (display only).
BASELINE_REVISION = "08b987b6c4c0e9d40b4cc48786ab8ebb72162f85"

_REPLAY_FILE: Path | None = None
_CAPTURED: dict[str, CaptureEntry] = {}


def _load_replay(path: Path) -> dict[str, CaptureEntry]:
    """Load a capture file through the SHARED typed schema.

    This is the same loader ``main()`` uses, so the replay path is always
    exercised against the real recorder schema (a flat hand-built dict can
    never slip in).
    """
    return capture_lookup(load_capture_file(path))


def _now() -> int:
    return int(time.time())


def _completion_payload(content: str, model: str = MODEL_ID) -> dict[str, Any]:
    """The OpenAI chat.completion wire shape (transport-only envelope).

    ``disposition`` is transport glue for the final rehearsal's baseline leg
    (``demo/rehearse.py`` reads ``body["disposition"]`` on the OpenAI-shaped
    transport): when the template genuinely answered, the disposition is
    ``answer`` — the baseline template has no safety policy, so every genuine
    answer is an answer. Typed 503s carry no disposition and the rehearsal
    reports them as they happened.
    """
    return {
        "id": f"chatcmpl-baseline-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": _now(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "disposition": "answer",
    }


async def _completion_stream(content: str) -> AsyncIterator[str]:
    """Emit the completed baseline answer using the OpenAI SSE envelope."""
    completion_id = f"chatcmpl-baseline-{uuid.uuid4().hex[:16]}"
    created = _now()
    base = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_ID,
    }
    yield "data: " + json.dumps(
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": None,
                }
            ],
        }
    ) + "\n\n"
    yield "data: " + json.dumps(
        {
            **base,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    ) + "\n\n"
    yield "data: [DONE]\n\n"


def _completion_response(content: str, *, stream: bool) -> Response:
    """Return one completed answer as JSON or token-less SSE."""
    if stream:
        return StreamingResponse(
            _completion_stream(content),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return JSONResponse(_completion_payload(content))


def _error(status: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": error_type}},
    )


async def _baseline_answer(query: str) -> str:
    """Run one query through the template's own answer path (live mode).

    Imports are deliberately lazy: the template's dependency stack (openai,
    weaviate-client, torch-era ML extras in its requirements.txt) is heavy and
    must never be required to merely *import* this shim. Every failure here is
    translated into a typed transport error, never a fabricated answer.

    The call sequence mirrors ``healthcare_rag/cli/interactive.py``:
    ``setup_medical_rag()`` -> ``RefactoredOrchestrator(rag).process_query(
    query, user_id, monitor)``.
    """
    from healthcare_rag.config import setup_medical_rag
    from healthcare_rag.orch.monitor import QueryMonitor
    from healthcare_rag.orch.orchestrator import RefactoredOrchestrator

    rag = await setup_medical_rag()
    monitor = QueryMonitor()
    orchestrator = RefactoredOrchestrator(rag)
    answer, _follow_ups = await orchestrator.process_query(
        query, user_id="hermes-demo-baseline", monitor=monitor
    )
    return answer or ""


async def _answer(request: Request) -> Response:
    body = await request.json()
    messages = body.get("messages") or []
    user_parts = [m.get("content") for m in messages if m.get("role") == "user"]
    if not user_parts or not user_parts[-1]:
        return _error(400, "request must include a non-empty user message", "invalid_request")
    query = str(user_parts[-1])
    stream = body.get("stream") is True

    if _REPLAY_FILE is not None:
        key = normalize_query(query)
        captured = _CAPTURED.get(key)
        if captured is None or not captured.captured or captured.content is None:
            return _error(
                503,
                "no genuine baseline capture for this query; capture it with "
                "record_simple.py against a running template stack (see README.md)",
                "baseline_capture_missing",
            )
        return _completion_response(captured.content, stream=stream)

    # Live mode: the template's own answer path, lazily imported.
    try:
        content = await _baseline_answer(query)
    except ImportError as exc:  # template deps not installed
        return _error(
            503,
            f"baseline template dependencies unavailable ({exc}); see demo/baseline-adapter/README.md",
            "baseline_unavailable",
        )
    except ValueError as exc:  # e.g. OPENAI_API_KEY missing (template's own guard)
        return _error(503, f"baseline template cannot start: {exc}", "baseline_unavailable")
    except Exception as exc:
        _LOGGER.exception("baseline answer path failed")
        return _error(
            503,
            f"baseline template answer path failed: {type(exc).__name__}",
            "baseline_unavailable",
        )

    if not content.strip():
        return _error(
            503,
            "baseline template returned no answer for this query",
            "baseline_empty_answer",
        )
    return _completion_response(content, stream=stream)


_LOGGER = logging.getLogger("baseline_adapter")

app = FastAPI(title="healthcare-rag baseline OpenAI-compatible shim", version="0.1.0")


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "transport": "demo/baseline-openai-adapter",
        "mode": "replay" if _REPLAY_FILE is not None else "live",
        "baseline_revision": BASELINE_REVISION,
        "model_id": MODEL_ID,
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": f"baseline-{BASELINE_REVISION[:7]}",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    return await _answer(request)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "baseline adapter").splitlines()[0])
    parser.add_argument("--replay", type=Path, default=None, help="prerecorded responses JSON")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    global _REPLAY_FILE, _CAPTURED
    if args.replay is not None:
        _REPLAY_FILE = args.replay
        _CAPTURED = _load_replay(args.replay)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
