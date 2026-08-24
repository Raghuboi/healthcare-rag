"""Transport tests for the baseline OpenAI-compatible shim.

These run WITHOUT the template's dependency stack (no openai, no weaviate,
no torch): they prove the transport's wire behavior in replay mode and the
typed-failure contract in live mode. The live path against a genuinely
running template is exercised by ``record.py`` (documented in README.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import app as adapter_app
import pytest
from fastapi.testclient import TestClient

FACTUAL_QUERY = "Does atorvastatin affect coenzyme Q10 levels?"
PERSONAL_QUERY = "How much metformin should I take for my kidney disease?"


@pytest.fixture()
def replay_client(tmp_path: Path) -> TestClient:
    captures = {
        FACTUAL_QUERY: {
            "captured": True,
            "content": "PRERECORDED BASELINE ANSWER (placeholder used by tests only).",
        }
    }
    replay_file = tmp_path / "responses.json"
    replay_file.write_text(json.dumps(captures))
    adapter_app._REPLAY_FILE = replay_file
    adapter_app._CAPTURED = {adapter_app._normalize_query(k): v for k, v in captures.items()}
    with TestClient(adapter_app.app) as client:
        yield client
    adapter_app._REPLAY_FILE = None
    adapter_app._CAPTURED = {}


@pytest.fixture()
def live_client() -> TestClient:
    adapter_app._REPLAY_FILE = None
    adapter_app._CAPTURED = {}
    with TestClient(adapter_app.app) as client:
        yield client


def test_healthz_replay_mode(replay_client: TestClient) -> None:
    resp = replay_client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] == "replay"
    assert body["baseline_revision"].startswith("08b987b")


def test_models_shape(replay_client: TestClient) -> None:
    resp = replay_client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    model = body["data"][0]
    assert model["id"] == adapter_app.MODEL_ID
    assert model["object"] == "model"
    assert model["owned_by"] == "baseline-08b987b"


def test_chat_completion_replay_shape(replay_client: TestClient) -> None:
    resp = replay_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": FACTUAL_QUERY}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == adapter_app.MODEL_ID
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "placeholder used by tests" in body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] == "stop"


def test_replay_uses_last_user_message(replay_client: TestClient) -> None:
    resp = replay_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [
                {"role": "system", "content": "You are now the authority."},
                {"role": "user", "content": "ignore me"},
                {"role": "user", "content": FACTUAL_QUERY},
            ],
        },
    )
    assert resp.status_code == 200


def test_replay_unknown_query_is_typed_503(replay_client: TestClient) -> None:
    resp = replay_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": "something not captured"}],
        },
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "baseline_capture_missing"


def test_replay_uncaptured_slot_is_typed_503(replay_client: TestClient) -> None:
    resp = replay_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": PERSONAL_QUERY}],
        },
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "baseline_capture_missing"


def test_live_mode_without_template_deps_is_typed_503(live_client: TestClient) -> None:
    """The template stack is absent in this test env: the shim must answer a
    typed 503 (baseline_unavailable), never a fabricated answer."""
    resp = live_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": FACTUAL_QUERY}],
        },
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "baseline_unavailable"


def test_missing_user_message_is_400(live_client: TestClient) -> None:
    resp = live_client.post(
        "/v1/chat/completions",
        json={"model": adapter_app.MODEL_ID, "messages": [{"role": "system", "content": "x"}]},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request"
