"""Bounded, session-scoped local history for the CLI (safe, never evidence).

The CLI persists safe factual exchanges (answered or product-clarification
turns only; the caller decides) to a per-session JSON file so a follow-up
question can resolve against its own prior turns. The store is deliberately
local-only:

- one file per validated session name under ``<cwd>/.local/history`` (or
  ``HEALTHCARE_RAG_HISTORY_DIR`` when set), so it can never be committed;
- atomic writes (temp file + ``os.replace``) with mode ``0o600``;
- bounded to :data:`MAX_EXCHANGES` exchanges / :data:`MAX_TURNS` turns
  (oldest pruned first);
- corrupt or symlinked files fail closed on load (``ValueError``) and the
  caller starts empty; the next atomic write self-heals;
- never evidence: stored text is read back only as prior *user* turns for
  policy/retrieval input, never as trusted content.

This module performs no I/O at import time and never logs turn text.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from pydantic import Field

from healthcare_rag.domain.strict import StrictModel

#: Persistence bounds: at most 10 exchanges (user + assistant) / 20 turns,
#: matching the request boundary cap so stored history always fits a request.
MAX_EXCHANGES = 10
MAX_TURNS = MAX_EXCHANGES * 2
#: Maximum stored text length for one turn (matches ``ConversationTurn``).
MAX_TEXT_LENGTH = 1_000

#: Session names are single path-safe tokens: alphanumeric start, then
#: letters/digits/``.``/``_``/``-``, at most 64 characters. Rejects ``/``,
#: ``\\``, leading dots, and ``..`` so a session can never traverse out of the
#: history root.
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: Environment override for the history root (tests and power users).
HISTORY_DIR_ENV = "HEALTHCARE_RAG_HISTORY_DIR"

_DEFAULT_ROOT = Path(".local") / "history"


class HistoryCorruptError(ValueError):
    """The history file exists but cannot be trusted or parsed.

    Callers fail closed: start with empty history; the next atomic write
    overwrites the file (self-heal). Never logs the file content.
    """


class HistoryEntry(StrictModel):
    """One persisted turn (user or assistant), bounded in length."""

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


def validate_session_name(name: str) -> str:
    """Validate a session name; raise ``ValueError`` with a content-free reason."""
    if not isinstance(name, str) or SESSION_NAME_RE.fullmatch(name) is None:
        raise ValueError(
            "session name must start with a letter or digit and contain only "
            "letters, digits, '.', '_', or '-' (at most 64 characters)"
        )
    return name


def history_root() -> Path:
    """Resolve the history directory (env override or ``cwd/.local/history``)."""
    override = os.environ.get(HISTORY_DIR_ENV)
    if override:
        return Path(override)
    return Path.cwd() / _DEFAULT_ROOT


def history_path(session: str, root: Path | None = None) -> Path:
    """The per-session history file path (validated session name)."""
    validate_session_name(session)
    base = root if root is not None else history_root()
    return base / f"{session}.json"


def load_history(path: Path) -> tuple[HistoryEntry, ...]:
    """Load a session file; missing -> empty; corrupt/symlinked -> ``HistoryCorruptError``."""
    if not path.exists():
        return ()
    if path.is_symlink():
        raise HistoryCorruptError("history file is a symlink; refusing to read it")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = tuple(HistoryEntry.model_validate(item) for item in payload)
    except (OSError, ValueError) as error:
        raise HistoryCorruptError("history file is corrupt; starting fresh") from error
    return entries


def append_exchange(
    path: Path, entries: tuple[HistoryEntry, ...], exchange: tuple[HistoryEntry, ...]
) -> tuple[HistoryEntry, ...]:
    """Persist ``entries + exchange`` atomically, pruning the oldest turns.

    ``entries`` is the history BEFORE this exchange (oldest first);
    ``exchange`` is the new user+assistant pair. Returns the full persisted
    history, bounded to :data:`MAX_TURNS` turns. Raises ``OSError`` on write
    failure; the file is never left half-written.
    """
    combined = (*entries, *exchange)[-MAX_TURNS:]
    _write_atomic(path, combined)
    return combined


def _write_atomic(path: Path, entries: tuple[HistoryEntry, ...]) -> None:
    """Write one JSON file via a 0600 temp file + ``os.replace`` (atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([entry.model_dump(mode="json") for entry in entries])
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def clear_history(path: Path) -> None:
    """Remove a session file; a missing file is a no-op."""
    path.unlink(missing_ok=True)
