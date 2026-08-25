"""Deterministic unit tests for the provider bridge (demo/baseline-adapter).

Real local HTTP fakes (http.server in threads) for the DeepSeek and TEI
upstreams — no live network, no credentials. Covers: chat translation
(model substitution, json_schema/json_object -> json_object, tools
passthrough, model echo), bearer auth via both transport headers, request
hygiene (400 non-dict / 413 oversized), provider errors (5xx retry -> 502,
4xx no-retry -> 400, persistent 429 -> 429, timeout -> 504, transient 429
recovers), embeddings (envelope, indices, dimension, multi-chunk batching,
bounded retries), no-secret output, and health that never calls the paid
upstream.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import pytest_asyncio

import bridge
from bridge import app

#: Pinned bridge bearer token used by the fake clients in every test.
TEST_TOKEN = "sk-bridge-token-0123456789"


# ---------------------------------------------------------------------------
# Local HTTP fakes
# ---------------------------------------------------------------------------

class FakeDeepSeek:
    """Minimal OpenAI-shaped chat upstream with per-test behavior switches."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status = 200
        self.status_fn: "callable | None" = None  # per-request status override
        self.response_override: dict | None = None
        self.error_message = ""
        self.sleep_s = 0.0
        self.calls = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        handler = self._make_handler()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    def _make_handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - silence
                pass

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw)
                except Exception:
                    payload = {}
                fake.requests.append(payload)
                fake.calls += 1
                if fake.sleep_s:
                    time.sleep(fake.sleep_s)
                status = fake.status_fn(fake.calls) if fake.status_fn else fake.status
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            {"error": {"message": fake.error_message or "provider boom", "type": "upstream"}}
                        ).encode()
                    )
                    return
                if fake.response_override is not None:
                    body = fake.response_override
                else:
                    body = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "deepseek-v4-flash",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps({"ok": "yes"}),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                    }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

        return Handler


class FakeTEI:
    """Minimal TEI /embed upstream (bare list-of-lists response)."""

    def __init__(self, dim: int = 1024) -> None:
        self.requests: list[dict] = []
        self.dim = dim
        self.status = 200
        self.status_fn: "callable | None" = None
        self.error_message = ""
        self.sleep_s = 0.0
        self.calls = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - silence
                pass

            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                fake.requests.append(json.loads(raw))
                fake.calls += 1
                if fake.sleep_s:
                    time.sleep(fake.sleep_s)
                status = fake.status_fn(fake.calls) if fake.status_fn else fake.status
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        json.dumps({"error": fake.error_message or "tei boom"}).encode()
                    )
                    return
                payload = fake.requests[-1]
                inputs = payload.get("inputs", [])
                if isinstance(inputs, str):
                    inputs = [inputs]
                vectors = [
                    [round((i + 1) * 0.001, 6) for _ in range(fake.dim)]
                    for i in range(len(inputs))
                ]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(vectors).encode())

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


@pytest_asyncio.fixture
async def fakes(monkeypatch):
    """Start fake DeepSeek + TEI, point the bridge at them, reset counters."""
    ds = FakeDeepSeek()
    tei = FakeTEI()
    ds_url = ds.start()
    tei_url = tei.start()
    monkeypatch.setattr(bridge, "DEEPSEEK_BASE_URL", ds_url.rstrip("/"))
    monkeypatch.setattr(bridge, "TEI_BASE_URL", tei_url.rstrip("/"))
    monkeypatch.setattr(bridge, "API_KEY", "sk-test-secret-0123456789")
    monkeypatch.setattr(bridge, "BRIDGE_AUTH_TOKEN", TEST_TOKEN)
    monkeypatch.setattr(bridge, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(bridge, "MAX_RETRIES", 3)
    monkeypatch.setattr(bridge, "CHAT_TIMEOUT", 5.0)
    monkeypatch.setattr(bridge, "EMBED_TIMEOUT", 5.0)
    monkeypatch.setattr(bridge, "MAX_BODY_BYTES", 1_000_000)
    for key in bridge.COUNTERS:
        bridge.COUNTERS[key] = 0
    bridge.CHAT_BY_MODEL.clear()
    bridge.CHAT_BY_KIND.clear()
    try:
        yield ds, tei
    finally:
        ds.stop()
        tei.stop()


async def _chat(client: httpx.AsyncClient, **overrides):
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.1,
    }
    payload.update(overrides)
    return await client.post("http://bridge.test/v1/chat/completions", json=payload)


async def _embed(client: httpx.AsyncClient, **overrides):
    payload = {"model": "text-embedding-ada-002", "input": "hello"}
    payload.update(overrides)
    return await client.post("http://bridge.test/v1/embeddings", json=payload)


def _client(headers: dict | None = None) -> httpx.AsyncClient:
    """Authed ASGI client (defaults to the pinned bridge bearer token)."""
    default = {"Authorization": f"Bearer {TEST_TOKEN}"}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://bridge.test",
        headers=default if headers is None else headers,
    )


# ---------------------------------------------------------------------------
# Chat translation
# ---------------------------------------------------------------------------

async def test_chat_model_substitution_and_echo(fakes):
    ds, _tei = fakes
    async with _client() as client:
        resp = await _chat(client, model="gpt-4o-mini")
        assert resp.status_code == 200
        assert ds.requests[-1]["model"] == "deepseek-v4-flash"
        assert ds.requests[-1]["messages"] == [{"role": "user", "content": "hello"}]
        assert resp.json()["model"] == "gpt-4o-mini"  # echoed back to the caller
        assert resp.json()["choices"][0]["message"]["content"] == json.dumps({"ok": "yes"})
        resp = await _chat(client, model="gpt-4o")
        assert resp.status_code == 200
        assert ds.requests[-1]["model"] == "deepseek-v4-flash"
        assert resp.json()["model"] == "gpt-4o"


async def test_chat_json_schema_translated_to_json_object(fakes):
    ds, _tei = fakes
    schema = {"type": "json_schema", "json_schema": {"name": "X", "strict": True, "schema": {}}}
    async with _client() as client:
        resp = await _chat(client, response_format=schema)
    assert resp.status_code == 200
    sent = ds.requests[-1]
    assert sent["response_format"] == {"type": "json_object"}
    # a system message containing the word "json" must have been appended
    contents = " ".join(m.get("content", "") for m in sent["messages"] if isinstance(m, dict))
    assert "json" in contents.lower()
    assert sent["messages"][0]["content"] == "hello"  # original message untouched


async def test_chat_json_object_converges_on_same_branch(fakes):
    """json_object input takes the SAME translation branch as json_schema."""
    ds, _tei = fakes
    async with _client() as client:
        resp = await _chat(client, response_format={"type": "json_object"})
    assert resp.status_code == 200
    sent = ds.requests[-1]
    assert sent["response_format"] == {"type": "json_object"}
    contents = " ".join(m.get("content", "") for m in sent["messages"] if isinstance(m, dict))
    assert "json" in contents.lower()
    assert sent["messages"][0]["content"] == "hello"


async def test_chat_tools_passthrough(fakes):
    ds, _tei = fakes
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_lipitor",
                "description": "Get information about Lipitor",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "query_lipitor", "arguments": json.dumps({"query": "coq10"})},
        }
    ]
    ds.response_override = {
        "id": "chatcmpl-tools",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-v4-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    async with _client() as client:
        resp = await _chat(client, tools=tools, tool_choice="auto")
    assert resp.status_code == 200
    sent = ds.requests[-1]
    assert sent["tools"] == tools
    assert sent["tool_choice"] == "auto"
    assert resp.json()["choices"][0]["message"]["tool_calls"] == tool_calls
    assert resp.json()["model"] == "gpt-4o-mini"


async def test_stream_rejected(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await _chat(client, stream=True)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "streaming_not_supported"


async def test_missing_model_rejected(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await _chat(client, model="")
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request"


# ---------------------------------------------------------------------------
# Bearer auth + request hygiene
# ---------------------------------------------------------------------------

async def test_bearer_required_and_wrong_token_rejected(fakes):
    """Both endpoints fail closed (401) without or with a wrong token."""
    _ds, _tei = fakes
    async with _client(headers={}) as client:
        resp = await _chat(client)
    assert resp.status_code == 401
    assert resp.json()["error"]["type"] == "unauthorized"
    assert resp.headers.get("www-authenticate") == "Bearer"
    async with _client(headers={"Authorization": "Bearer wrong-token"}) as client:
        resp = await _chat(client)
    assert resp.status_code == 401
    async with _client(headers={}) as client:
        resp = await _embed(client)
    assert resp.status_code == 401
    assert resp.json()["error"]["type"] == "unauthorized"


async def test_embeddings_accepts_x_openai_api_key_header(fakes):
    """Weaviate text2vec-openai forwards X-OpenAI-Api-Key to the bridge."""
    _ds, _tei = fakes
    async with _client(headers={"X-OpenAI-Api-Key": TEST_TOKEN}) as client:
        resp = await _embed(client)
    assert resp.status_code == 200
    assert len(resp.json()["data"]) == 1


async def test_non_dict_bodies_are_typed_400(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await client.post("http://bridge.test/v1/chat/completions", json=["not", "a", "dict"])
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request"
        resp = await client.post("http://bridge.test/v1/embeddings", json=42)
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request"


async def test_oversized_bodies_are_413(fakes, monkeypatch):
    _ds, _tei = fakes
    monkeypatch.setattr(bridge, "MAX_BODY_BYTES", 64)
    async with _client() as client:
        resp = await _chat(client, messages=[{"role": "user", "content": "x" * 500}])
        assert resp.status_code == 413
        assert resp.json()["error"]["type"] == "request_too_large"
        resp = await _embed(client, input="y" * 500)
        assert resp.status_code == 413
        assert resp.json()["error"]["type"] == "request_too_large"


# ---------------------------------------------------------------------------
# Provider errors
# ---------------------------------------------------------------------------

async def test_chat_provider_5xx_retries_then_typed_502(fakes):
    ds, _tei = fakes
    ds.status = 500
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"
    assert ds.calls == 3  # bounded retry budget, no infinite loop


async def test_chat_provider_429_then_200_recovers(fakes):
    ds, _tei = fakes
    ds.status_fn = lambda call: 429 if call == 1 else 200  # transient rate limit
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 200
    assert resp.json()["model"] == "gpt-4o-mini"
    assert ds.calls == 2  # retried once after the 429


async def test_chat_persistent_429_surfaces_429(fakes):
    ds, _tei = fakes
    ds.status = 429
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 429  # accurate, not masked as 502
    assert resp.json()["error"]["type"] == "upstream_rate_limited"
    assert ds.calls == 3


async def test_chat_provider_400_no_retry(fakes):
    ds, _tei = fakes
    ds.status = 400
    ds.error_message = "bad param"
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "provider_request_error"
    assert ds.calls == 1  # 4xx (non-429) must not retry


async def test_chat_provider_timeout_504(fakes, monkeypatch):
    ds, _tei = fakes
    ds.sleep_s = 2.0
    monkeypatch.setattr(bridge, "CHAT_TIMEOUT", 0.3)
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "upstream_timeout"


async def test_chat_upstream_down_504(fakes, monkeypatch):
    ds, _tei = fakes
    ds.stop()
    monkeypatch.setattr(bridge, "DEEPSEEK_BASE_URL", "http://127.0.0.1:1")
    async with _client() as client:
        resp = await _chat(client)
    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "upstream_timeout"


# ---------------------------------------------------------------------------
# No-secret output
# ---------------------------------------------------------------------------

async def test_no_secret_in_response_or_logs(fakes, caplog, monkeypatch):
    ds, _tei = fakes
    secret = "sk-live-secret-abcdef-123456"
    monkeypatch.setattr(bridge, "API_KEY", secret)
    # provider error echoes the key back -> bridge must redact it
    ds.status = 500
    ds.error_message = f"auth failed with Bearer {secret}"
    caplog.set_level(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger="baseline_bridge"):
        async with _client() as client:
            resp = await _chat(client, messages=[{"role": "user", "content": f"my key is {secret}"}])
    assert resp.status_code == 502
    text = resp.text
    assert secret not in text
    assert "Bearer [REDACTED]" in text or "sk-live-secret" not in text
    assert secret not in caplog.text
    # the prompt (user message) must never appear in logs either
    assert "my key is" not in caplog.text


async def test_bridge_tokens_never_leak_in_errors(fakes, monkeypatch):
    """Both the upstream key and the bridge token are scrubbed everywhere."""
    _ds, _tei = fakes
    monkeypatch.setattr(bridge, "BRIDGE_AUTH_TOKEN", "sk-bridge-secret-xyz")
    scrubbed = bridge._redact("unauthorized Bearer sk-bridge-secret-xyz")
    assert "sk-bridge-secret-xyz" not in scrubbed
    assert "Bearer [REDACTED]" in scrubbed
    monkeypatch.setattr(bridge, "API_KEY", "sk-upstream-secret-abc")
    scrubbed = bridge._redact("key is sk-upstream-secret-abc")
    assert "sk-upstream-secret-abc" not in scrubbed


async def test_chat_logs_never_contain_messages(fakes, caplog):
    _ds, _tei = fakes
    caplog.set_level(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger="baseline_bridge"):
        async with _client() as client:
            await _chat(client, messages=[{"role": "user", "content": "PROMPT-SENTINEL-QUERY"}])
    assert "PROMPT-SENTINEL-QUERY" not in caplog.text


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

async def test_embeddings_single_string(fakes):
    _ds, tei = fakes
    async with _client() as client:
        resp = await _embed(client, model="text-embedding-ada-002", input="hello world")
        assert resp.status_code == 200
        assert tei.requests[-1] == {"inputs": ["hello world"], "normalize": True}
        body = resp.json()
        assert body["object"] == "list"
        assert len(body["data"]) == 1
        item = body["data"][0]
        assert item["object"] == "embedding"
        assert item["index"] == 0
        assert len(item["embedding"]) == tei.dim
        assert body["model"] == "text-embedding-ada-002"
        assert body["usage"]["prompt_tokens"] >= 1
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"]
        # any model name is accepted and echoed back (Weaviate text2vec-openai)
        resp = await _embed(client, model="text-embedding-3-large")
        assert resp.status_code == 200
        assert resp.json()["model"] == "text-embedding-3-large"


async def test_embeddings_batch_stable_indices(fakes):
    _ds, tei = fakes
    texts = ["alpha", "beta", "gamma"]
    async with _client() as client:
        resp = await _embed(client, input=texts)
    assert resp.status_code == 200
    assert tei.requests[-1] == {"inputs": texts, "normalize": True}
    body = resp.json()
    assert [d["index"] for d in body["data"]] == [0, 1, 2]
    # vectors differ per input position (deterministic fake)
    assert body["data"][0]["embedding"] != body["data"][1]["embedding"]
    # dimension stable across all items
    assert {len(d["embedding"]) for d in body["data"]} == {tei.dim}


async def test_embeddings_multi_chunk_batch(fakes):
    """>32 inputs must be chunked (TEI caps at 32) and all chunks returned."""
    _ds, tei = fakes
    texts = [f"text-{i}" for i in range(40)]
    async with _client() as client:
        resp = await _embed(client, input=texts)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["data"]) == 40
    assert [d["index"] for d in body["data"]] == list(range(40))
    assert len(tei.requests) == 2  # 32 + 8
    assert len(tei.requests[0]["inputs"]) == 32
    assert len(tei.requests[1]["inputs"]) == 8


async def test_embeddings_provider_5xx_retries_then_typed_502(fakes):
    _ds, tei = fakes
    tei.status = 500
    async with _client() as client:
        resp = await _embed(client)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"
    assert tei.calls == 3  # bounded retries on 5xx


async def test_embeddings_429_then_200_recovers(fakes):
    _ds, tei = fakes
    tei.status_fn = lambda call: 429 if call == 1 else 200  # transient rate limit
    async with _client() as client:
        resp = await _embed(client)
    assert resp.status_code == 200
    assert len(resp.json()["data"]) == 1
    assert tei.calls == 2


async def test_embeddings_persistent_429_surfaces_429(fakes):
    _ds, tei = fakes
    tei.status = 429
    async with _client() as client:
        resp = await _embed(client)
    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "upstream_rate_limited"
    assert tei.calls == 3


async def test_embeddings_timeout_504(fakes, monkeypatch):
    _ds, tei = fakes
    tei.sleep_s = 2.0
    monkeypatch.setattr(bridge, "EMBED_TIMEOUT", 0.3)
    async with _client() as client:
        resp = await _embed(client)
    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "upstream_timeout"


async def test_embeddings_invalid_input_400(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await _embed(client, input=42)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request"


# ---------------------------------------------------------------------------
# Health + models + pure translation helpers
# ---------------------------------------------------------------------------

async def test_healthz_makes_no_deepseek_call(fakes):
    """Health must NOT hit the paid/authenticated upstream — TEI only."""
    ds, tei = fakes
    async with _client() as client:
        resp = await client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"] == "deepseek-v4-flash"
    assert body["upstreams"] == {"tei": "ok"}
    assert body["deepseek_configured"] is True
    assert ds.calls == 0  # the paid provider was never contacted


async def test_models_endpoint(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await client.get("/v1/models")
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert "deepseek-v4-flash" in ids
    assert "gpt-4o-mini" in ids
    assert "gpt-4o" in ids


def test_translate_request_plain_unchanged():
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.1}
    out = bridge._translate_request(body)
    assert out["model"] == bridge.DEEPSEEK_MODEL
    assert "response_format" not in out
    assert out["messages"] == body["messages"]
    assert out["temperature"] == 0.1


def test_translate_response_model_echo():
    body = {"id": "x", "object": "chat.completion", "model": "deepseek-v4-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                         "finish_reason": "stop"}]}
    out = bridge._translate_response(body, "gpt-4o-mini")
    assert out["model"] == "gpt-4o-mini"
    assert out["choices"] == body["choices"]


def test_redact_scrubs_bearer():
    assert "Bearer [REDACTED]" in bridge._redact("failed with Bearer sk-abc123")
    assert "sk-abc123" not in bridge._redact("failed with Bearer sk-abc123")
