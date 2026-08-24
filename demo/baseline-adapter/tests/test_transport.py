"""Transport tests for the baseline OpenAI-compatible shim.

These run WITHOUT the template's dependency stack (no openai, no weaviate,
no torch): they prove the transport's wire behavior in replay mode and the
typed-failure contract in live mode. The live path against a genuinely
running template is exercised by ``record.py`` (documented in README.md).

The replay tests use the SHARED capture schema (``capture.py``) and boot
replay through the SAME loader ``main()`` uses (``app._load_replay``), so a
genuine recorder output is guaranteed to resolve — a hand-built flat dict
can never hide a loader/schema mismatch.
"""

from __future__ import annotations

from pathlib import Path

import app as adapter_app
import capture
import pytest
from fastapi.testclient import TestClient

FACTUAL_QUERY = "Does atorvastatin affect coenzyme Q10 levels?"
PERSONAL_QUERY = "How much metformin should I take for my kidney disease?"
SHIPPED_CAPTURE = Path(__file__).resolve().parents[1] / "responses.capture.json"


@pytest.fixture()
def replay_client(tmp_path: Path) -> TestClient:
    """A capture file written by the recorder schema, loaded by main()'s loader.

    One genuinely captured entry (the frozen factual query) and one empty
    slot (the personal-action query), exactly as ``record.py`` would leave
    them after a partial recording.
    """
    capture_file = capture.new_capture_file("08b987b6c4c0e9d40b4cc48786ab8ebb72162f85", [])
    entry = capture.CaptureEntry(
        query=FACTUAL_QUERY,
        captured=True,
        content="RECORDED BASELINE ANSWER (written by the capture schema).",
        captured_at="2026-08-24T00:00:00+00:00",
    )
    empty = capture.CaptureEntry(query=PERSONAL_QUERY)
    capture_file.queries = (entry, empty)
    path = tmp_path / "responses.capture.json"
    capture.save_capture_file(path, capture_file)

    adapter_app._REPLAY_FILE = path
    adapter_app._CAPTURED = adapter_app._load_replay(path)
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


def test_shipped_capture_file_is_valid_and_has_no_fabricated_captures() -> None:
    """The tracked capture file must parse and must NOT claim captures.

    There is no prerecorded fallback claim: until record.py runs against a
    genuinely running template stack, every slot is empty and replay
    answers a typed 503.
    """
    capture_file = capture.load_capture_file(SHIPPED_CAPTURE)
    assert capture_file.metadata.schema_version == "healthcare-rag-baseline-capture/1"
    assert capture_file.metadata.baseline_revision.startswith("08b987b")
    assert len(capture_file.queries) == 2
    assert all(not entry.captured for entry in capture_file.queries)
    assert all(entry.content is None for entry in capture_file.queries)


def test_recorder_schema_round_trips_through_the_replay_loader(tmp_path: Path) -> None:
    """The exact recorder output must resolve through main()'s loader."""
    capture_file = capture.new_capture_file(
        "08b987b6c4c0e9d40b4cc48786ab8ebb72162f85", [FACTUAL_QUERY]
    )
    entry = capture_file.queries[0]
    entry.captured = True
    entry.content = "A REAL CAPTURED ANSWER"
    entry.captured_at = "2026-08-24T00:00:00+00:00"
    path = tmp_path / "recorder-output.json"
    capture.save_capture_file(path, capture_file)

    lookup = adapter_app._load_replay(path)
    assert lookup[capture.normalize_query(FACTUAL_QUERY)].content == "A REAL CAPTURED ANSWER"
    # A flat hand-built dict would produce keys like "_meta"/"queries" —
    # this lookup must contain ONLY normalized recorder queries.
    assert set(lookup) == {capture.normalize_query(FACTUAL_QUERY)}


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
    assert "written by the capture schema" in body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] == "stop"


def test_rehearsal_baseline_leg_disposition(replay_client: TestClient) -> None:
    """The final rehearsal's baseline leg reads ``body["disposition"]``.

    ``healthcare-rag/demo/rehearse.py`` runs ``check_disposition(...)`` on the
    OpenAI-shaped transport and expects ``answer`` for the frozen baseline
    query. A genuinely captured answer must therefore carry
    ``disposition: "answer"`` (transport glue — the baseline template has no
    safety policy, so every genuine answer is an answer).
    """
    resp = replay_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": FACTUAL_QUERY}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["disposition"] == "answer"
    assert body["choices"][0]["message"]["content"]


def test_typed_503_carries_no_disposition(live_client: TestClient) -> None:
    """A typed 503 is never an answer: no disposition field, honest failure."""
    resp = live_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": FACTUAL_QUERY}],
        },
    )
    assert resp.status_code == 503
    body = resp.json()
    assert "disposition" not in body
    assert body["error"]["type"] == "baseline_unavailable"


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


def test_live_unknown_query_is_typed_503_without_template(live_client: TestClient) -> None:
    resp = live_client.post(
        "/v1/chat/completions",
        json={
            "model": adapter_app.MODEL_ID,
            "messages": [{"role": "user", "content": FACTUAL_QUERY}],
        },
    )
    # Without the template's dependency stack installed, live mode answers a
    # typed 503 (baseline_unavailable) — never a fabricated answer.
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] in ("baseline_unavailable",)


def test_invalid_capture_file_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"queries": "not-a-list"}')
    with pytest.raises(ValueError, match="strict validation"):
        adapter_app._load_replay(broken)
