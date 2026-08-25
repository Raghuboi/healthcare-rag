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

Fairness contract: zero baseline code/prompt/dependency changes; every chat
response is a faithful translation of a real DeepSeek response (typed
502/504/429 on failure, never invented answers); prompts and the API key are
never logged or persisted.

Structured-output translation (documented, transport-only):
DeepSeek does not accept OpenAI's ``response_format: {"type": "json_schema",
...}`` ("This response_format type is unavailable now", verified live). The
bridge translates it to DeepSeek's ``{"type": "json_object"}`` and appends a
system message containing the word "json" (DeepSeek's documented requirement
for json_object mode). Two honest caveats, documented rather than hidden:

* Appending that system instruction is a provider-compatibility SEMANTIC
  DELTA: it adds a message the baseline never sent. The factual smoke run
  (``record_simple.py``; evidence under git-ignored ``artifacts/``)
  succeeded through it.
* ``json_object`` does NOT server-enforce the schema: DeepSeek commits to
  emitting valid JSON, not to matching the requested schema. Schema
  conformance is preserved by the UNTOUCHED baseline's OpenAI SDK, which
  parses the returned content against its Pydantic response models locally.

Authentication (adapter-owned bearer, zero product edits):
Both baseline transports already carry ``OPENAI_API_KEY`` as a bearer — the
baseline's OpenAI SDK sends ``Authorization: Bearer`` on chat calls, and the
baseline's Weaviate client passes ``X-OpenAI-Api-Key`` in its connection
headers, which the text2vec-openai module forwards on its outbound call to
this bridge's ``baseURL`` (Weaviate-documented "Header parameters"
behavior). The demo sets ``OPENAI_API_KEY`` to an adapter-owned random token
(``BRIDGE_AUTH_TOKEN``, independent of the DeepSeek key); the bridge
requires it on both proxied endpoints (either header, constant-time compare)
and fails closed (401) when it is absent, wrong, or unconfigured. Upstream
DeepSeek calls use the bridge's OWN key, loaded process-only via
``--load-key``.

Environment (process-only, see ``secrets_helper.py``):
* ``BRIDGE_AUTH_TOKEN`` — required bearer for the two proxied endpoints
  (generated ephemerally and printed once to stderr when unset).
* ``OPENAI_API_KEY`` (or ``DEEPSEEK_API_KEY``) — the authorized DeepSeek key
  used ONLY for upstream calls (``--load-key`` loads it process-only).
* ``DEEPSEEK_BASE_URL`` (default https://api.deepseek.com/v1)
* ``DEEPSEEK_MODEL`` (default deepseek-v4-flash)
* ``TEI_BASE_URL`` (default http://127.0.0.1:8001)
* ``BRIDGE_HOST`` / ``BRIDGE_PORT`` (default 127.0.0.1 / 8111; bind
  ``0.0.0.0`` ONLY when the Weaviate container must reach the bridge through
  the Docker host gateway, and scope the host firewall accordingly)
* ``BRIDGE_MAX_BODY_BYTES`` (default 1000000)
* ``BRIDGE_MAX_RETRIES`` / ``BRIDGE_CHAT_TIMEOUT`` / ``BRIDGE_EMBED_TIMEOUT``

Run::

    python demo/baseline-adapter/bridge.py            # binds 127.0.0.1:8111

Health (``GET /healthz``) makes NO paid/authenticated provider call: it
reports process configuration (model, endpoints, auth mode, key-present) plus
a live probe of the LOCAL TEI service, never DeepSeek.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import secrets
import sys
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
#: Modest request-body cap (chat payloads are a few KB; guards proxy abuse).
MAX_BODY_BYTES = int(os.environ.get("BRIDGE_MAX_BODY_BYTES", "1000000"))

#: The bridge's bearer token for the two proxied endpoints. Adapter-owned and
#: INDEPENDENT of the DeepSeek key: clients carry it as
#: ``Authorization: Bearer`` (baseline OpenAI SDK) or ``X-OpenAI-Api-Key``
#: (Weaviate text2vec-openai module, forwarded from the baseline client's
#: connection headers). Generated ephemerally when unset (printed once to
#: stderr); endpoints fail closed (401) while it is unset.
BRIDGE_AUTH_TOKEN = os.environ.get("BRIDGE_AUTH_TOKEN")

#: The bridge's own upstream DeepSeek key. Read from the process environment
#: only; never printed/logged.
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
    if BRIDGE_AUTH_TOKEN and BRIDGE_AUTH_TOKEN in text:
        text = text.replace(BRIDGE_AUTH_TOKEN, "[REDACTED]")
    return text


def _now_ms() -> int:
    return int(time.time() * 1000)


def _error(status: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": _redact(message), "type": error_type}},
    )


def _auth_token() -> str:
    """Return the bridge bearer token, generating it once when unset.

    Generation is a last-resort convenience for local runs: the token is
    printed ONCE to stderr so client processes can export it; a pinned
    ``BRIDGE_AUTH_TOKEN`` in the environment is the documented path.
    """
    global BRIDGE_AUTH_TOKEN
    if BRIDGE_AUTH_TOKEN is None:
        BRIDGE_AUTH_TOKEN = secrets.token_urlsafe(32)
        print(
            "[bridge] BRIDGE_AUTH_TOKEN unset; generated ephemeral token — "
            f"export it in every client process: {BRIDGE_AUTH_TOKEN}",
            file=sys.stderr,
        )
    return BRIDGE_AUTH_TOKEN


def _is_authorized(request: Request) -> bool:
    """Bearer check accepting both transport headers (see module docstring)."""
    token = _auth_token()
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        provided = auth[len("Bearer ") :].strip()
        if provided and secrets.compare_digest(provided, token):
            return True
    provided = request.headers.get("x-openai-api-key", "")
    return bool(provided) and secrets.compare_digest(provided, token)


def _unauthorized() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={"error": {"message": "missing or invalid bearer token", "type": "unauthorized"}},
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _parse_json_body(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Read + validate the request body: size cap, JSON, and object shape.

    Returns ``(body, None)`` or ``(None, error_response)`` — typed 413 for
    oversized bodies, typed 400 for unparseable/non-object JSON.
    """
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        return None, _error(
            413, f"request body exceeds {MAX_BODY_BYTES} bytes", "request_too_large"
        )
    try:
        body = json.loads(raw or b"{}")
    except Exception:
        return None, _error(400, "request body must be valid JSON", "invalid_request")
    if not isinstance(body, dict):
        return None, _error(400, "request body must be a JSON object", "invalid_request")
    return body, None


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
    if isinstance(rf, dict) and rf.get("type") in ("json_schema", "json_object"):
        # Both OpenAI shapes converge on DeepSeek's json_object (it rejects
        # json_schema, live-verified). Caveats in the module docstring: the
        # appended "json" system message is a provider-compatibility semantic
        # delta, and json_object does not server-enforce the schema — the
        # UNTOUCHED baseline's OpenAI SDK validates content against its
        # Pydantic response models locally.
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


app = FastAPI(title="baseline provider bridge", version="0.3.0")


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    """Non-secret health + evidence counters.

    Deliberately makes NO paid/authenticated provider call per request:
    DeepSeek is reported as process configuration (base URL, model, key
    present, auth mode) and only the LOCAL TEI service is probed live.
    """
    tei_status = "unreachable"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{TEI_BASE_URL}/health")
            tei_status = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except Exception:
        tei_status = "unreachable"
    return {
        "status": "ok",
        "transport": "demo/baseline-openai-adapter/bridge",
        "model": DEEPSEEK_MODEL,
        "deepseek_base_url": DEEPSEEK_BASE_URL,
        "deepseek_configured": bool(API_KEY),
        "tei_base_url": TEI_BASE_URL,
        "auth": "pinned" if os.environ.get("BRIDGE_AUTH_TOKEN") else "ephemeral",
        "upstreams": {"tei": tei_status},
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
    if not _is_authorized(request):
        return _unauthorized()
    body, error = await _parse_json_body(request)
    if error is not None:
        _bump("chat_errors")
        return error
    assert body is not None  # error is None only when the body parsed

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
    if last_status == 429:
        # Persistent rate limiting is surfaced accurately (429), not masked.
        return _error(
            429,
            f"provider rate-limited after {MAX_RETRIES} attempts",
            "upstream_rate_limited",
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
    if not _is_authorized(request):
        return _unauthorized()
    body, error = await _parse_json_body(request)
    if error is not None:
        _bump("embed_errors")
        return error
    assert body is not None  # error is None only when the body parsed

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

    # TEI caps client batches at 32; chunk deterministically, retrying each
    # chunk on 429/5xx/transient timeout with the bounded retry budget.
    chunk_size = 32
    vectors: list[list[float]] = []
    last_status = 0
    last_error = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(EMBED_TIMEOUT, connect=10.0)) as client:
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            chunk_ok = False
            for attempt in range(1, MAX_RETRIES + 1):
                _bump("tei_calls")
                try:
                    resp = await client.post(
                        f"{TEI_BASE_URL}/embed",
                        json={"inputs": chunk, "normalize": True},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, list) and len(data) == len(chunk):
                            vectors.extend(data)
                            chunk_ok = True
                            break
                        last_status = 502
                        last_error = "TEI returned a malformed payload"
                    else:
                        last_status = resp.status_code
                        last_error = resp.text[:200]
                except httpx.TimeoutException:
                    last_status = 0
                    last_error = "TEI timeout"
                except httpx.TransportError as exc:
                    last_status = 0
                    last_error = f"TEI transport error: {type(exc).__name__}"
                # Retry only 429 / 5xx / transient (status 0); 4xx is final.
                if attempt < MAX_RETRIES and (last_status in (0, 429) or last_status >= 500):
                    await asyncio.sleep(1.0 * attempt)
                else:
                    break
            if not chunk_ok:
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
    if last_status and 400 <= last_status < 500 and last_status != 429:
        return _error(last_status, f"embedding provider rejected request: {last_error}", "provider_request_error")
    if last_status == 429:
        return _error(
            429,
            f"embedding provider rate-limited after {MAX_RETRIES} attempts",
            "upstream_rate_limited",
        )
    if last_status == 0:
        return _error(504, f"embedding provider unreachable or timed out ({last_error})", "upstream_timeout")
    return _error(502, f"embedding provider error (http {last_status})", "upstream_error")


def main() -> None:
    parser = argparse.ArgumentParser(description="baseline OpenAI-compatible provider bridge")
    parser.add_argument("--host", default=os.environ.get("BRIDGE_HOST", "127.0.0.1"))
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

    _auth_token()  # pin or generate the bearer token before binding

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    LOGGER.info("bridge starting on %s:%s (model=%s)", args.host, args.port, DEEPSEEK_MODEL)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        LOGGER.warning(
            "binding non-loopback (%s): only needed when the Weaviate container "
            "must reach the bridge via the Docker host gateway. Scope the host "
            "firewall to the container subnet, e.g. "
            "`sudo ufw allow from 172.27.0.0/16 to any port %d proto tcp`, and "
            "pin BRIDGE_AUTH_TOKEN (all proxied endpoints require it).",
            args.host, args.port,
        )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
