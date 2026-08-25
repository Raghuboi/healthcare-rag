from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.models import MAX_PRIOR_TURNS
from healthcare_rag.history import (
    HISTORY_DIR_ENV,
    MAX_EXCHANGES,
    MAX_TEXT_LENGTH,
    MAX_TURNS,
    HistoryCorruptError,
    HistoryEntry,
    append_exchange,
    bounded_history_text,
    clear_history,
    history_path,
    history_root,
    load_history,
    validate_session_name,
)

VALID_SESSIONS = ("default", "lipitor-session-1", "a.b_c-d", "X", "0")
INVALID_SESSIONS = ("", "../x", "a/b", "..", ".hidden", "-lead", "a b", "a\\b", "a:b", "a" * 65)


def _entry(role: str, text: str) -> HistoryEntry:
    return HistoryEntry(role=role, text=text)


def _exchange(user_text: str, assistant_text: str) -> tuple[HistoryEntry, HistoryEntry]:
    return (_entry("user", user_text), _entry("assistant", assistant_text))


def test_append_writes_atomic_json_and_round_trips(tmp_path: Path) -> None:
    path = history_path("demo", root=tmp_path)
    entries = _exchange(
        "What is the storage instruction for Lipitor?", "Store between 15 and 30 C."
    )
    stored = append_exchange(path, (), entries)
    assert stored == entries
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [{"role": item["role"], "text": item["text"]} for item in payload] == [
        {"role": "user", "text": "What is the storage instruction for Lipitor?"},
        {"role": "assistant", "text": "Store between 15 and 30 C."},
    ]
    assert all(item["timestamp"].endswith("Z") for item in payload)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_history(path) == entries
    leftovers = [item for item in tmp_path.iterdir() if item.name != "demo.json"]
    assert leftovers == []  # atomic write leaves no temp files
    # Live request bounds (4,000 chars) are bounded to the 1,000-char persistence
    # contract (bounded_history_text) and still round-trip.
    request_sized = (
        HistoryEntry(role="user", text=bounded_history_text("q" * 4_000)),
        HistoryEntry(role="assistant", text=bounded_history_text("a" * 4_000)),
    )
    assert [entry.text for entry in request_sized] == ["q" * 1_000, "a" * 1_000]
    assert append_exchange(path, (), request_sized) == request_sized
    assert load_history(path) == request_sized
    # Entries are validated at the domain boundary.
    with pytest.raises(ValidationError):
        HistoryEntry(role="system", text="hi")
    with pytest.raises(ValidationError):
        HistoryEntry(role="user", text="")
    with pytest.raises(ValidationError):
        HistoryEntry(role="assistant", text="x" * (MAX_TEXT_LENGTH + 1))
    # Clear removes the file and tolerates a missing file.
    clear_history(path)
    assert not path.exists()
    clear_history(path)  # missing file is a no-op


def test_append_accumulates_and_prunes_oldest_turns(tmp_path: Path) -> None:
    path = history_path("prune", root=tmp_path)
    entries: tuple[HistoryEntry, ...] = ()
    for index in range(MAX_EXCHANGES + 2):
        entries = append_exchange(path, entries, _exchange(f"user-{index}", f"answer-{index}"))

    assert len(entries) == MAX_TURNS == MAX_EXCHANGES * 2 == MAX_PRIOR_TURNS
    assert (entries[0].role, entries[0].text) == ("user", "user-2")
    assert (entries[-1].role, entries[-1].text) == (
        "assistant",
        f"answer-{MAX_EXCHANGES + 1}",
    )
    assert load_history(path) == entries


def test_load_missing_is_empty_and_bad_files_fail_closed(tmp_path: Path) -> None:
    assert load_history(history_path("missing", root=tmp_path)) == ()
    corrupt = history_path("corrupt", root=tmp_path)
    corrupt.write_text("not json {{{", encoding="utf-8")
    with pytest.raises(HistoryCorruptError):
        load_history(corrupt)
    shape = history_path("shape", root=tmp_path)
    shape.write_text(json.dumps({"role": "user"}), encoding="utf-8")
    with pytest.raises(HistoryCorruptError):
        load_history(shape)
    real = history_path("real", root=tmp_path)
    append_exchange(real, (), _exchange("q", "a"))
    link = history_path("link", root=tmp_path)
    os.symlink(real, link)
    with pytest.raises(HistoryCorruptError):
        load_history(link)


def test_session_names_are_confined_and_root_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in VALID_SESSIONS:
        assert validate_session_name(name) == name
    for name in INVALID_SESSIONS:
        with pytest.raises(ValueError, match="session name"):
            validate_session_name(name)
    assert history_path("demo", root=tmp_path) == tmp_path / "demo.json"
    with pytest.raises(ValueError, match="session name"):
        history_path("../escape", root=tmp_path)
    # The env override redirects the root; unset falls back to the XDG default.
    monkeypatch.setenv(HISTORY_DIR_ENV, str(tmp_path / "alt"))
    assert history_root() == tmp_path / "alt"
    monkeypatch.delenv(HISTORY_DIR_ENV, raising=False)
    assert str(history_root()).endswith(os.path.join(".local", "history"))


def test_history_never_logs_turn_text(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    secret = "MY_PRIVATE_QUESTION_42"
    path = history_path("quiet", root=tmp_path)
    with caplog.at_level("DEBUG"):
        append_exchange(path, (), _exchange(secret, "answer"))
        load_history(path)
        clear_history(path)
    assert secret not in caplog.text
    assert caplog.records == []
