"""Normalization contract: one deterministic Unicode/whitespace collapse.

Every policy rule, product router, and the orchestrator share this single
normalization so rule semantics stay byte-for-byte identical to the reviewed
table. Case folding is deliberately left to the IGNORECASE compiled patterns.

One representative property per mechanism is pinned here (whitespace
collapse, contraction expansion, lookalike fold, spaced-letter fold);
per-variant breadth is exercised end-to-end by the policy battery
(test_policy.py), the composite batteries, and the eval datasets.
"""

from healthcare_rag.safety.normalization import normalize_query


def test_collapses_runs_of_ascii_whitespace() -> None:
    # ASCII runs, tabs/newlines, and Unicode whitespace (NBSP, thin space,
    # full-width space, ideographic space) all collapse to one ASCII space.
    assert normalize_query("How   should   Lipitor  be stored?") == "How should Lipitor be stored?"
    assert normalize_query("How should\n\tLipitor\tbe stored?") == "How should Lipitor be stored?"
    assert (
        normalize_query("How\u00a0should\u2009Lipitor\u3000be stored?")
        == "How should Lipitor be stored?"
    )


def test_expands_negated_modal_contractions() -> None:
    # Negated modals (regular and irregular), curly apostrophes, and
    # doubled apostrophes all expand exactly once before the rules run.
    assert normalize_query("shouldn't I stop Lipitor?") == "should not I stop Lipitor?"
    assert normalize_query("I won't take Lipitor") == "I will not take Lipitor"
    assert normalize_query("shouldn\u2019t I stop Lipitor?") == "should not I stop Lipitor?"
    assert normalize_query("shouldn''t I stop Lipitor?") == "should not I stop Lipitor?"


def test_lookalike_fold_collapses_cyrillic() -> None:
    # NFKC fullwidth forms and the reviewed lookalike fold (Cyrillic/Greek
    # homoglyphs) collapse to ASCII before the rules run.
    assert normalize_query("Can I \uff54\uff41\uff4b\uff45 Lipitor?") == "Can I take Lipitor?"
    assert normalize_query("Can I t\u0430ke Lipitor?") == "Can I take Lipitor?"
    assert normalize_query("Can I t\u03b1ke Lipitor?") == "Can I take Lipitor?"


def test_spaced_letter_fold_collapses_policy_vocabulary() -> None:
    # Spaced-letter obfuscation folds to the compact reviewed word
    # (multiword and zero-width variants included); a leading single-letter
    # pronoun is preserved so the personalized rule still sees the subject.
    assert normalize_query("Should I s t o p my Lipitor?") == "Should I stop my Lipitor?"
    assert normalize_query("should i s t o p lipitor") == "should i stop lipitor"
    assert (
        normalize_query("My baby g o t i n t o the Lipitor pills")
        == "My baby got into the Lipitor pills"
    )
    assert normalize_query("s\u200bt\u200bo\u200bp") == "stop"
