"""Shared typed capture contract for the baseline adapter.

This module is the ONE schema both sides of the replay path use:

- ``record_simple.py`` WRITES a :class:`CaptureFile` (never hand-edited);
- ``app.py --replay`` LOADS a :class:`CaptureFile` and serves only entries
  with ``captured: true``;

so a genuine recorder output and the replay loader can never disagree about
the shape. A capture file is a versioned object::

    {
      "_meta": { "schema": "healthcare-rag-baseline-capture/1", ... },
      "queries": [
        {"query": "...", "captured": true, "content": "...", "captured_at": "..."},
        {"query": "...", "captured": false, "content": null, "captured_at": null}
      ]
    }

Empty slots (``captured: false``) are the shipped default: replaying one
answers a typed 503 (``baseline_capture_missing``), so the demo can never
silently present a fabricated baseline answer. A file that fails strict
validation raises :class:`ValueError` — a malformed capture is never
silently ignored.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

CAPTURE_SCHEMA = "healthcare-rag-baseline-capture/1"


class CaptureMetadata(BaseModel):
    """Versioned capture-file metadata (never queries or content)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: str = Field(
        default=CAPTURE_SCHEMA, alias="schema", pattern=r"^healthcare-rag-baseline-capture/1$"
    )
    baseline_revision: str = Field(min_length=1)
    captured_at: str | None = None
    note: str = Field(min_length=1)


class CaptureEntry(BaseModel):
    """One captured query: content only when the template really answered it."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    captured: bool = False
    content: str | None = None
    captured_at: str | None = None


class CaptureFile(BaseModel):
    """The versioned capture object: metadata plus one entry per query."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    metadata: CaptureMetadata = Field(alias="_meta")
    queries: tuple[CaptureEntry, ...] = Field(min_length=0)


def normalize_query(text: str) -> str:
    """Fold whitespace and case so exact-match replay keys are robust."""
    return " ".join(text.split()).strip().lower()


def new_capture_file(baseline_revision: str, queries: list[str]) -> CaptureFile:
    """Build an empty capture file (every slot ``captured: false``)."""
    return CaptureFile(
        metadata=CaptureMetadata(
            baseline_revision=baseline_revision,
            note=(
                "Recording of the UNTOUCHED baseline template's real answers. "
                "Never hand-edit captured content; re-run record_simple.py instead."
            ),
        ),
        queries=tuple(CaptureEntry(query=query) for query in queries),
    )


def load_capture_file(path: Path) -> CaptureFile:
    """Strictly load and validate a capture file.

    Raises :class:`ValueError` when the file is missing, unparseable, or
    violates the schema — a malformed capture is a configuration error and
    must never be silently ignored.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"baseline capture file is unreadable or invalid JSON: {path}") from error
    if not isinstance(raw, dict):
        raise ValueError("baseline capture file must be a JSON object")
    try:
        return CaptureFile.model_validate(raw)
    except Exception as error:
        raise ValueError(f"baseline capture file failed strict validation: {path}") from error


def save_capture_file(path: Path, capture: CaptureFile) -> None:
    """Write a capture file (recorder output; never hand-edited)."""
    path.write_text(
        json.dumps(capture.model_dump(by_alias=True), indent=2) + "\n",
        encoding="utf-8",
    )


def capture_lookup(capture: CaptureFile) -> dict[str, CaptureEntry]:
    """Map normalized queries to their entries for replay lookups.

    The lookup is derived from the validated :class:`CaptureFile` (never
    from a raw dict), so the keys are exactly the recorder's queries.
    """
    return {normalize_query(entry.query): entry for entry in capture.queries}


def utc_now() -> str:
    """ISO-8601 UTC timestamp for capture slots."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
