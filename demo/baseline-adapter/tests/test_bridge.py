"""Deterministic unit tests for the provider bridge (demo/baseline-adapter).

Uses real local HTTP fakes (http.server in threads) for the DeepSeek and TEI
upstreams — no live network, no credentials. Covers:

* chat translation: model substitution, json_schema -> json_object
  structured-output translation, tools passthrough, response model echo-back;
* provider errors: 5xx retry budget -> typed 502, 4xx no-retry -> typed 400,
  timeout -> typed 504;
* no-secret output: the API key never appears in responses or captured logs;
* embeddings: OpenAI envelope shape, stable indices, dimension, usage,
  provider errors.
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

pytestmark = pytest.mark.asyncio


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
        self.error_message = ""
        self.sleep_s = 0.0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - silence
                pass

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                fake.requests.append(json.loads(raw))
                if fake.sleep_s:
                    time.sleep(fake.sleep_s)
                if fake.status != 200:
                    self.send_response(fake.status)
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
    monkeypatch.setattr(bridge, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(bridge, "MAX_RETRIES", 3)
    monkeypatch.setattr(bridge, "CHAT_TIMEOUT", 5.0)
    monkeypatch.setattr(bridge, "EMBED_TIMEOUT", 5.0)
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


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bridge.test")


# ---------------------------------------------------------------------------
# Chat translation
# ---------------------------------------------------------------------------

async def test_chat_model_substitution_and_echo(fakes):
    ds, _tei = fakes
    async with _client() as client:
        resp = await _chat(client, model="gpt-4o-mini")
    assert resp.status_code == 200
    sent = ds.requests[-1]
    assert sent["model"] == "deepseek-v4-flash"
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    body = resp.json()
    assert body["model"] == "gpt-4o-mini"  # echoed back to the caller
    assert body["choices"][0]["message"]["content"] == json.dumps({"ok": "yes"})


async def test_chat_gpt4o_model_also_substituted(fakes):
    ds, _tei = fakes
    async with _client() as client:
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


async def test_embeddings_any_model_name_accepted(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await _embed(client, model="text-embedding-3-large")
    assert resp.status_code == 200
    assert resp.json()["model"] == "text-embedding-3-large"


async def test_embeddings_provider_5xx_typed_502(fakes):
    _ds, tei = fakes
    tei.status = 500
    async with _client() as client:
        resp = await _embed(client)
    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_error"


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
# Models + pure translation helpers
# ---------------------------------------------------------------------------

async def test_models_endpoint(fakes):
    _ds, _tei = fakes
    async with _client() as client:
        resp = await client.get("/v1/models")
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert "deepseek-v4-flash" in ids
    assert "gpt-4o-mini" in ids
    assert "gpt-4o" in ids


def test_translate_request_pure():
    body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "X", "strict": True, "schema": {"type": "object"}},
        },
    }
    out = bridge._translate_request(body)
    assert out["model"] == bridge.DEEPSEEK_MODEL
    assert out["response_format"] == {"type": "json_object"}
    # original message preserved at the front, json instruction appended
    assert out["messages"][0]["content"] == "hi"
    assert "json" in out["messages"][-1]["content"].lower()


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
