"""OpenAI-compatible provider bridge for the UNTOUCHED baseline template.

What this is
------------
A transparent transport bridge, owned by ``demo/baseline-adapter``, that lets
the untouched baseline template (``healthcare_rag`` at the repo root, frozen
at ``08b987b``) run end-to-end WITHOUT any provider credentials of its own:

* ``POST /v1/chat/completions`` — accepts the baseline's hardcoded model names
  (``gpt-4o-mini``, ``gpt-4o``), faithfully proxies messages / tools /
  structured-output requirements to DeepSeek's ``deepseek-v4-flash``, and
  translates the response back into the OpenAI shape the baseline's SDK
  expects (including the requested model name in the envelope).
* ``POST /v1/embeddings`` — accepts Weaviate ``text2vec-openai`` request
  shapes (any model name), calls the local TEI embedding service
  (Qwen3-Embedding-0.6B, 1024 dims), and returns an OpenAI embeddings
  envelope with stable indices / dimension / usage.

Fairness contract (unchanged from the shim):
* Zero changes to baseline product code, prompts, retrieval, or dependencies.
* The bridge never fabricates content: every chat response is a faithful
  translation of a real DeepSeek response; provider failures are typed
  transport errors (502/504), never invented answers.
* The bridge never logs or persists prompts, messages, or the API key —
  only non-secret request metadata (endpoint, requested model, status,
  duration, token counts) for evidence.

Structured-output translation (documented, transport-only):
DeepSeek does not accept OpenAI's ``response_format: {"type": "json_schema",
...}`` ("This response_format type is unavailable now", verified live). The
bridge translates it to DeepSeek's ``{"type": "json_object"}`` and appends a
system message containing the word "json" (DeepSeek's documented requirement
for json_object mode). The baseline's OpenAI SDK parses the returned JSON
content against its Pydantic response models locally, so the structured
contract is preserved without touching baseline prompts.

Environment (process-only, see ``secrets_helper.py``):
* ``OPENAI_API_KEY`` (or ``DEEPSEEK_API_KEY``) — the authorized DeepSeek key.
* ``DEEPSEEK_BASE_URL`` (default https://api.deepseek.com/v1)
* ``DEEPSEEK_MODEL`` (default deepseek-v4-flash)
* ``TEI_BASE_URL`` (default http://127.0.0.1:8001)
* ``BRIDGE_HOST`` / ``BRIDGE_PORT`` (default 0.0.0.0 / 8111)

Run::

    python demo/baseline-adapter/bridge.py            # binds 0.0.0.0:8111
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import time
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from secrets_helper import deepseek_key

LOGGER = logging.getLogger("baseline_bridge")

DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
TEI_BASE_URL = os.environ.get("TEI_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
MAX_RETRIES = int(os.environ.get("BRIDGE_MAX_RETRIES", "3"))
CHAT_TIMEOUT = float(os.environ.get("BRIDGE_CHAT_TIMEOUT", "90"))
EMBED_TIMEOUT = float(os.environ.get("BRIDGE_EMBED_TIMEOUT", "30"))

#: The bridge's bearer token (the authorized DeepSeek key). Read from the
#: process environment only; never printed/logged.
API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""

#: Static model catalogue served at /v1/models (informational only).
MODELS = [
    {"id": DEEPSEEK_MODEL, "object": "model", "owned_by": "deepseek"},
    {"id": "gpt-4o-mini", "object": "model", "owned_by": "bridged"},
    {"id": "gpt-4o", "object": "model", "owned_by": "bridged"},
]

#: In-memory, non-secret evidence counters (reset on restart).
COUNTERS: dict[str, int] = {
    "chat_requests": 0,
    "deepseek_calls": 0,
    "embeddings_requests": 0,
    "tei_calls": 0,
    "chat_errors": 0,
    "embed_errors": 0,
}
CHAT_BY_MODEL: dict[str, int] = {}
CHAT_BY_KIND: dict[str, int] = {}

#: Bearer-looking substrings to scrub from any surfaced provider message.
_KEY_SCRUB = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)


def _redact(text: str) -> str:
    """Never let a credential-looking token escape into logs or responses."""
    text = _KEY_SCRUB.sub("Bearer [REDACTED]", text or "")
    if API_KEY and API_KEY in text:
        text = text.replace(API_KEY, "[REDACTED]")
    return text


def _now_ms() -> int:
    return int(time.time() * 1000)


def _error(status: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": _redact(message), "type": error_type}},
    )


def _bump(counter: str) -> None:
    COUNTERS[counter] = COUNTERS.get(counter, 0) + 1


def _kind_of(body: dict[str, Any]) -> str:
    if body.get("stream"):
        return "stream"
    if body.get("tools"):
        return "tools"
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in ("json_schema", "json_object"):
        return "structured"
    return "plain"


def _translate_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate one baseline chat request into the DeepSeek wire shape.

    Faithful: messages, tools, tool_choice, temperature, and every other
    parameter are forwarded verbatim. Only the model id is substituted, and
    OpenAI's json_schema response_format is translated to DeepSeek's
    json_object (with a "json" keyword system message, as DeepSeek requires).
    """
    out = dict(body)
    out["model"] = DEEPSEEK_MODEL

    rf = out.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        # DeepSeek rejects json_schema (live-verified); json_object + the
        # baseline's local Pydantic parsing preserves the structured contract.
        out["response_format"] = {"type": "json_object"}
        messages = list(out.get("messages") or [])
        if not any(
            isinstance(m.get("content"), str) and "json" in m["content"].lower()
            for m in messages
            if isinstance(m, dict)
        ):
            messages = messages + [
                {
                    "role": "system",
                    "content": (
                        "Respond in JSON format: output exactly one valid JSON "
                        "object with no surrounding text."
                    ),
                }
            ]
        out["messages"] = messages
    elif isinstance(rf, dict) and rf.get("type") == "json_object":
        messages = list(out.get("messages") or [])
        if not any(
            isinstance(m.get("content"), str) and "json" in m["content"].lower()
            for m in messages
            if isinstance(m, dict)
        ):
            messages = messages + [
                {
                    "role": "system",
                    "content": (
                        "Respond in JSON format: output exactly one valid JSON "
                        "object with no surrounding text."
                    ),
                }
            ]
        out["messages"] = messages
    return out


def _translate_response(body: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Translate a DeepSeek chat response back into the requested model name.

    Everything else (choices, message content/tool_calls, finish_reason,
    usage, id) is passed through verbatim — the baseline's SDK parses the
    content against its own response models locally.
    """
    out = dict(body)
    out["model"] = requested_model
    return out


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate for the embeddings usage envelope.

    OpenAI usage is informational here; this is a stable, documented
    heuristic (chars/4, min 1) — never a claim of model-specific tokenization.
    """
    return max(1, (len(text) + 3) // 4)


app = FastAPI(title="baseline provider bridge", version="0.2.0")


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    """Non-secret health + evidence counters (upstream checks best-effort)."""
    upstreams: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            r = await client.get(f"{DEEPSEEK_BASE_URL}/models",
                                 headers={"Authorization": f"Bearer {API_KEY}"})
            upstreams["deepseek"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        except Exception:
            upstreams["deepseek"] = "unreachable"
        try:
            r = await client.get(f"{TEI_BASE_URL}/health")
            upstreams["tei"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        except Exception:
            upstreams["tei"] = "unreachable"
    return {
        "status": "ok",
        "transport": "demo/baseline-openai-adapter/bridge",
        "model": DEEPSEEK_MODEL,
        "upstreams": upstreams,
        "counters": dict(COUNTERS),
        "chat_by_model": dict(CHAT_BY_MODEL),
        "chat_by_kind": dict(CHAT_BY_KIND),
    }


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": MODELS}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    started = _now_ms()
    _bump("chat_requests")
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        _bump("chat_errors")
        return _error(400, "request body must be valid JSON", "invalid_request")

    requested_model = body.get("model")
    if not isinstance(requested_model, str) or not requested_model:
        _bump("chat_errors")
        return _error(400, "request must include a non-empty model", "invalid_request")

    kind = _kind_of(body)
    CHAT_BY_MODEL[requested_model] = CHAT_BY_MODEL.get(requested_model, 0) + 1
    CHAT_BY_KIND[kind] = CHAT_BY_KIND.get(kind, 0) + 1

    if body.get("stream"):
        _bump("chat_errors")
        return _error(
            400,
            "streaming is not supported by the baseline bridge "
            "(the baseline process_query_simple path never streams)",
            "streaming_not_supported",
        )

    if not API_KEY:
        _bump("chat_errors")
        return _error(503, "bridge has no API key in its environment", "bridge_unconfigured")

    translated = _translate_request(body)

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    last_status = 0
    last_error = ""
    response_body: dict[str, Any] | None = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(CHAT_TIMEOUT, connect=10.0)) as client:
        for attempt in range(1, MAX_RETRIES + 1):
            _bump("deepseek_calls")
            try:
                resp = await client.post(
                    f"{DEEPSEEK_BASE_URL}/chat/completions",
                    json=translated,
                    headers=headers,
                )
                try:
                    response_body = resp.json()
                except Exception:
                    response_body = None
                last_status = resp.status_code
                if resp.status_code == 200 and isinstance(response_body, dict):
                    break
                last_error = (
                    response_body.get("error", {}).get("message", "")
                    if isinstance(response_body, dict)
                    else resp.text[:200]
                )
                # 4xx other than 429 is a caller/provider contract error: no retry.
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(1.0 * attempt)
            except httpx.TimeoutException:
                last_status = 0
                last_error = "provider timeout"
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(1.0 * attempt)
            except httpx.TransportError as exc:
                last_status = 0
                last_error = f"provider transport error: {type(exc).__name__}"
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(1.0 * attempt)

    LOGGER.info(
        "chat model=%s kind=%s upstream=%s status=%s duration_ms=%d",
        requested_model, kind, DEEPSEEK_MODEL,
        last_status if response_body is not None else last_status,
        _now_ms() - started,
    )

    if response_body is not None and last_status == 200:
        return JSONResponse(_translate_response(response_body, requested_model))

    _bump("chat_errors")
    if last_status and 400 <= last_status < 500 and last_status != 429:
        return _error(
            last_status,
            f"provider rejected request: {last_error}" if last_error else "provider rejected request",
            "provider_request_error",
        )
    if last_status == 0:
        return _error(
            504,
            f"provider unreachable or timed out after {MAX_RETRIES} attempts "
            f"({last_error})",
            "upstream_timeout",
        )
    return _error(
        502,
        f"provider error after {MAX_RETRIES} attempts (http {last_status})",
        "upstream_error",
    )


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> JSONResponse:
    started = _now_ms()
    _bump("embeddings_requests")
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        _bump("embed_errors")
        return _error(400, "request body must be valid JSON", "invalid_request")

    model = body.get("model") or "text-embedding-ada-002"
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        texts = [raw_input]
    elif isinstance(raw_input, list) and all(isinstance(t, str) for t in raw_input):
        texts = raw_input
    else:
        _bump("embed_errors")
        return _error(400, "input must be a string or a list of strings", "invalid_request")
    if not texts:
        _bump("embed_errors")
        return _error(400, "input must not be empty", "invalid_request")

    # TEI caps client batches at 32; chunk deterministically.
    chunk_size = 32
    vectors: list[list[float]] = []
    last_status = 0
    last_error = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(EMBED_TIMEOUT, connect=10.0)) as client:
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            _bump("tei_calls")
            try:
                resp = await client.post(
                    f"{TEI_BASE_URL}/embed",
                    json={"inputs": chunk, "normalize": True},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        vectors.extend(data)
                        continue
                    last_status = resp.status_code
                    last_error = "TEI returned a non-list payload"
                else:
                    last_status = resp.status_code
                    last_error = resp.text[:200]
            except httpx.TimeoutException:
                last_status = 0
                last_error = "TEI timeout"
            except httpx.TransportError as exc:
                last_status = 0
                last_error = f"TEI transport error: {type(exc).__name__}"
            break

    LOGGER.info(
        "embeddings model=%s inputs=%d dims_ok=%s status=%s duration_ms=%d",
        model, len(texts),
        bool(vectors and len(vectors) == len(texts)),
        last_status if vectors and len(vectors) == len(texts) else (last_status or 0),
        _now_ms() - started,
    )

    if vectors and len(vectors) == len(texts):
        total_tokens = sum(_estimate_tokens(t) for t in texts)
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "embedding": vec, "index": idx}
                    for idx, vec in enumerate(vectors)
                ],
                "model": model,
                "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            }
        )

    _bump("embed_errors")
    if last_status and 400 <= last_status < 500:
        return _error(last_status, f"embedding provider rejected request: {last_error}", "provider_request_error")
    if last_status == 0:
        return _error(504, f"embedding provider unreachable or timed out ({last_error})", "upstream_timeout")
    return _error(502, f"embedding provider error (http {last_status})", "upstream_error")


def main() -> None:
    parser = argparse.ArgumentParser(description="baseline OpenAI-compatible provider bridge")
    parser.add_argument("--host", default=os.environ.get("BRIDGE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BRIDGE_PORT", "8111")))
    parser.add_argument(
        "--load-key",
        action="store_true",
        help="load the authorized DeepSeek key from the Hermes env file "
        "(dotenv_values only; never printed) into this process",
    )
    args = parser.parse_args()

    if args.load_key:
        key = deepseek_key()
        os.environ["OPENAI_API_KEY"] = key
        global API_KEY
        API_KEY = key

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    LOGGER.info("bridge starting on %s:%s (model=%s)", args.host, args.port, DEEPSEEK_MODEL)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
