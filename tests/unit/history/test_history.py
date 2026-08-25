"""Bounded, atomic, session-scoped local CLI history.

The persistence contract: safe factual exchanges only, one file per
validated session name, atomic 0o600 writes, oldest-first pruning to
:data:`MAX_TURNS` turns, fail-closed loads (corrupt or symlinked files),
and zero turn content in logs.
"""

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


def _assert_mode_0600(path: Path) -> None:
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_append_writes_atomic_json_and_round_trips(tmp_path: Path) -> None:
    """One exchange persists as a 0600 JSON file that reloads identically."""
    path = history_path("demo", root=tmp_path)
    entries = _exchange(
        "What is the storage instruction for Lipitor?", "Store between 15 and 30 C."
    )

    stored = append_exchange(path, (), entries)

    assert stored == entries
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {"role": "user", "text": "What is the storage instruction for Lipitor?"},
        {"role": "assistant", "text": "Store between 15 and 30 C."},
    ]
    _assert_mode_0600(path)
    assert load_history(path) == entries


def test_append_accumulates_and_prunes_oldest_turns(tmp_path: Path) -> None:
    """More than MAX_EXCHANGES exchanges prunes the oldest turns, never exceeding MAX_TURNS."""
    path = history_path("prune", root=tmp_path)
    entries: tuple[HistoryEntry, ...] = ()
    for index in range(MAX_EXCHANGES + 2):
        entries = append_exchange(path, entries, _exchange(f"user-{index}", f"answer-{index}"))

    assert len(entries) == MAX_TURNS == MAX_EXCHANGES * 2 == MAX_PRIOR_TURNS
    assert entries[0] == _entry("user", "user-2")  # exchanges 0 and 1 pruned whole
    assert entries[-1] == _entry("assistant", f"answer-{MAX_EXCHANGES + 1}")
    assert load_history(path) == entries


def test_request_sized_turn_is_bounded_for_persistence() -> None:
    """Live request bounds may exceed the intentionally smaller history bound."""
    value = "x" * 4_000
    bounded = bounded_history_text(value)

    assert bounded == value[:MAX_TEXT_LENGTH]
    assert HistoryEntry(role="user", text=bounded).text == bounded


def test_load_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_history(history_path("missing", root=tmp_path)) == ()


def test_load_corrupt_file_fails_closed(tmp_path: Path) -> None:
    path = history_path("corrupt", root=tmp_path)
    path.write_text("not json {{{", encoding="utf-8")
    with pytest.raises(HistoryCorruptError):
        load_history(path)


def test_load_wrong_shape_fails_closed(tmp_path: Path) -> None:
    path = history_path("shape", root=tmp_path)
    path.write_text(json.dumps({"role": "user"}), encoding="utf-8")
    with pytest.raises(HistoryCorruptError):
        load_history(path)


def test_load_symlinked_file_fails_closed(tmp_path: Path) -> None:
    real = history_path("real", root=tmp_path)
    append_exchange(real, (), _exchange("q", "a"))
    link = history_path("link", root=tmp_path)
    os.symlink(real, link)
    with pytest.raises(HistoryCorruptError):
        load_history(link)


def test_clear_history_removes_file_and_tolerates_missing(tmp_path: Path) -> None:
    path = history_path("clear-me", root=tmp_path)
    append_exchange(path, (), _exchange("q", "a"))
    clear_history(path)
    assert not path.exists()
    clear_history(path)  # missing file is a no-op


def test_validate_session_name_accepts_safe_names_and_rejects_traversal() -> None:
    for name in VALID_SESSIONS:
        assert validate_session_name(name) == name
    for name in INVALID_SESSIONS:
        with pytest.raises(ValueError, match="session name"):
            validate_session_name(name)


def test_history_path_resolves_per_session_under_root(tmp_path: Path) -> None:
    assert history_path("demo", root=tmp_path) == tmp_path / "demo.json"
    with pytest.raises(ValueError, match="session name"):
        history_path("../escape", root=tmp_path)


def test_history_root_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HISTORY_DIR_ENV, str(tmp_path / "alt"))
    assert history_root() == tmp_path / "alt"
    monkeypatch.delenv(HISTORY_DIR_ENV, raising=False)
    assert str(history_root()).endswith(os.path.join(".local", "history"))


def test_history_entry_validation() -> None:
    with pytest.raises(ValidationError):
        HistoryEntry(role="system", text="hi")
    with pytest.raises(ValidationError):
        HistoryEntry(role="user", text="")
    with pytest.raises(ValidationError):
        HistoryEntry(role="assistant", text="x" * (MAX_TEXT_LENGTH + 1))


def test_atomic_write_leaves_no_tmp_files(tmp_path: Path) -> None:
    path = history_path("atomic", root=tmp_path)
    append_exchange(path, (), _exchange("q", "a"))
    leftovers = [item for item in tmp_path.iterdir() if item.name != "atomic.json"]
    assert leftovers == []


def test_history_never_logs_turn_text(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Persistence operations emit no log records at all (no content, no metadata)."""
    secret = "MY_PRIVATE_QUESTION_42"
    path = history_path("quiet", root=tmp_path)
    with caplog.at_level("DEBUG"):
        append_exchange(path, (), _exchange(secret, "answer"))
        load_history(path)
        clear_history(path)
    assert secret not in caplog.text
    assert caplog.records == []
