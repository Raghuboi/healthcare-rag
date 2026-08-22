"""Normalization contract: one deterministic Unicode/whitespace collapse.

Every policy rule, product router, and the orchestrator share this single
normalization so rule semantics stay byte-for-byte identical to the reviewed
table. Case folding is deliberately left to the IGNORECASE compiled patterns.
"""

from healthcare_rag.safety.normalization import normalize_query


def test_collapses_runs_of_ascii_whitespace() -> None:
    assert normalize_query("How   should   Lipitor  be stored?") == "How should Lipitor be stored?"


def test_strips_leading_and_trailing_whitespace() -> None:
    assert normalize_query("  How should Lipitor be stored?  ") == "How should Lipitor be stored?"


def test_collapses_tabs_and_newlines() -> None:
    assert normalize_query("How should\n\tLipitor\tbe stored?") == "How should Lipitor be stored?"


def test_collapses_unicode_whitespace_to_ascii_space() -> None:
    # NBSP, thin space, full-width space, ideographic space.
    assert (
        normalize_query("How\u00a0should\u2009Lipitor\u3000be stored?")
        == "How should Lipitor be stored?"
    )


def test_empty_and_whitespace_only_input() -> None:
    assert normalize_query("") == ""
    assert normalize_query("   \t\n ") == ""


def test_normalization_does_not_case_fold() -> None:
    assert normalize_query("How should LIPITOR be stored?") == "How should LIPITOR be stored?"


def test_normalization_does_not_strip_punctuation() -> None:
    assert normalize_query("What does aspirin interact with?") == "What does aspirin interact with?"
