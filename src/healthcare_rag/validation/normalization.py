"""Deterministic normalization shared by the citation validator."""

from __future__ import annotations

import re

_WHITESPACE = re.compile(r"\s+")


def normalize_span(value: str) -> str:
    """Normalize insignificant whitespace while preserving wording and punctuation."""
    return _WHITESPACE.sub(" ", value).strip().casefold()
