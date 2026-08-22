"""Single deterministic normalization for every policy check.

This is the only normalization applied to policy input: all Unicode
whitespace runs collapse to single ASCII spaces and the string is stripped.
Case folding is deliberately left to the compiled IGNORECASE rule patterns so
rule semantics stay byte-for-byte identical to the reviewed table. Rules,
routing, and the orchestrator never re-normalize.
"""

from __future__ import annotations


def normalize_query(query: str) -> str:
    """Collapse all Unicode whitespace runs to single ASCII spaces.

    ``str.split()`` with no arguments treats every Unicode whitespace
    character (including NBSP, thin space, and full-width space) as a
    separator, so this one call handles tabs, newlines, and exotic spaces.
    """
    return " ".join(query.split())
