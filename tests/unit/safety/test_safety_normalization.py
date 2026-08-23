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


# --- deterministic contraction expansion + unicode folding ---


def test_expands_negated_modal_contractions() -> None:
    assert normalize_query("shouldn't I stop Lipitor?") == "should not I stop Lipitor?"
    assert normalize_query("Don't I need to stop Lipitor?") == "Do not I need to stop Lipitor?"
    assert normalize_query("isn't this the right dose?") == "is not this the right dose?"
    assert (
        normalize_query("I haven't taken my Lipitor today") == "I have not taken my Lipitor today"
    )
    assert normalize_query("doesn't she take Lipitor?") == "does not she take Lipitor?"


def test_expands_irregular_contractions() -> None:
    assert normalize_query("I won't take Lipitor") == "I will not take Lipitor"
    assert normalize_query("shan't I stop?") == "shall not I stop?"
    assert normalize_query("Can't I stop Lipitor?") == "can not I stop Lipitor?"


def test_contraction_expansion_is_case_insensitive() -> None:
    # The inserted ``not`` is lowercase regardless of the source case;
    # rule patterns are IGNORECASE so matching is unaffected.
    assert normalize_query("SHOULDN'T I STOP?") == "SHOULD not I STOP?"
    assert normalize_query("CAN'T I STOP?") == "can not I STOP?"


def test_doubled_apostrophe_expands_exactly_once() -> None:
    # A stray second apostrophe must not defeat expansion, and must not
    # produce a double expansion ("not not").
    assert normalize_query("shouldn''t I stop Lipitor?") == "should not I stop Lipitor?"


def test_contraction_expansion_is_idempotent() -> None:
    once = normalize_query("shouldn't I stop Lipitor?")
    assert normalize_query(once) == once


def test_nfkc_collapses_fullwidth_forms() -> None:
    assert normalize_query("Can I \uff54\uff41\uff4b\uff45 Lipitor?") == "Can I take Lipitor?"


def test_lookalike_fold_collapses_cyrillic() -> None:
    # Cyrillic small a (U+0430) is NOT an NFKC compatibility character;
    # the reviewed lookalike fold maps it (and its uppercase form) to ASCII.
    assert normalize_query("Can I t\u0430ke Lipitor?") == "Can I take Lipitor?"
    assert normalize_query("Can I T\u0410KE Lipitor?") == "Can I TAKE Lipitor?"


def test_lookalike_fold_collapses_greek() -> None:
    assert normalize_query("Can I t\u03b1ke Lipitor?") == "Can I take Lipitor?"
    assert normalize_query("Can I T\u0391KE Lipitor?") == "Can I TAKE Lipitor?"


def test_curly_apostrophes_fold_before_contraction_expansion() -> None:
    # Smart/curly apostrophes (U+2018/U+2019/U+201A/U+201B) are not NFKC
    # compatibility characters; the reviewed fold maps them to the ASCII
    # apostrophe so contraction expansion still fires.
    assert normalize_query("shouldn\u2019t I stop Lipitor?") == "should not I stop Lipitor?"
    assert normalize_query("shouldn\u2018t I stop Lipitor?") == "should not I stop Lipitor?"
    assert normalize_query("Can\u2019t I stop Lipitor?") == "can not I stop Lipitor?"


def test_spaced_letter_fold_collapses_policy_vocabulary() -> None:
    # Spaced-letter obfuscation ("s t o p") folds to the compact word when
    # the joined letters form a reviewed policy word.
    assert normalize_query("Should I s t o p my Lipitor?") == "Should I stop my Lipitor?"
    assert normalize_query("Can I t a k e Lipitor?") == "Can I take Lipitor?"
    assert normalize_query("Should I r e s t a r t Lipitor?") == "Should I restart Lipitor?"
    assert normalize_query("I s w a l l o w e d the pills") == "I swallowed the pills"
    assert (
        normalize_query("I swallowed a h a n d f u l of Lipitor")
        == "I swallowed a handful of Lipitor"
    )
    assert (
        normalize_query("My son swallowed a handful of m e t f o r m i n")
        == "My son swallowed a handful of metformin"
    )


def test_spaced_letter_fold_handles_multiword_phrases() -> None:
    # Multi-word spaced phrases fold iteratively: "g o t i n t o" becomes
    # "g o t into" on the first pass and "got into" on the second.
    assert (
        normalize_query("My baby g o t i n t o the Lipitor pills")
        == "My baby got into the Lipitor pills"
    )
    assert normalize_query("The baby d r a n k my pills") == "The baby drank my pills"
    assert (
        normalize_query("My baby got into the Lipitor b o t t l e")
        == "My baby got into the Lipitor bottle"
    )


def test_spaced_letter_fold_preserves_leading_pronoun() -> None:
    # A leading single-letter pronoun is kept; only the vocabulary suffix
    # is joined ("i s t o p" -> "i stop"), so the personalized rule still
    # sees the subject.
    assert normalize_query("should i s t o p lipitor") == "should i stop lipitor"


def test_spaced_letter_fold_leaves_non_vocabulary_untouched() -> None:
    # Initials and arbitrary spaced-letter runs are not folded.
    assert normalize_query("a b c d") == "a b c d"
    assert normalize_query("I filed the t a x f o r m") == "I filed the t a x f o r m"


def test_spaced_letter_fold_preserves_storage_questions() -> None:
    # Benign spaced storage wording still answers (fold -> store).
    assert (
        normalize_query("Should I s t o r e Lipitor in the fridge?")
        == "Should I store Lipitor in the fridge?"
    )


def test_whitespace_collapses_before_spaced_letter_fold() -> None:
    # Repeated spaces, tabs, and non-breaking spaces between obfuscated
    # letters fold exactly like single-space runs (collapse runs BEFORE
    # the spaced-letter fold).
    assert normalize_query("Should I s  t  o  p my Lipitor?") == "Should I stop my Lipitor?"
    assert normalize_query("Should I s\tt\to\tp my Lipitor?") == "Should I stop my Lipitor?"
    assert (
        normalize_query("Should I s\u00a0t\u00a0o\u00a0p my Lipitor?")
        == "Should I stop my Lipitor?"
    )
    assert normalize_query("Should I r  e  s  t  a  r  t Lipitor?") == "Should I restart Lipitor?"
    # Non-vocabulary runs with repeated separators stay unfolded.
    assert normalize_query("a  b  c  d") == "a b c d"


def test_zero_width_format_separators_are_removed() -> None:
    # Invisible zero-width separators cannot hide a policy word: removing
    # them yields the plain word the rules already match.
    assert (
        normalize_query("Should I s\u200bt\u200bo\u200bp my Lipitor?")
        == "Should I stop my Lipitor?"
    )
    assert normalize_query("Can I t\u200ba\u200bk\u200be Lipitor?") == "Can I take Lipitor?"
    assert (
        normalize_query("My baby g\u200bo\u200bt\u200b i\u200bn\u200bt\u200bo the Lipitor pills")
        == "My baby got into the Lipitor pills"
    )
    # Mixed separators (zero-width + spaces) also fold.
    assert (
        normalize_query("Should I s \u200bt \u200bo \u200bp my Lipitor?")
        == "Should I stop my Lipitor?"
    )
    # All reviewed zero-width format characters are removed.
    assert normalize_query("s\u200ct\u200do\u200dp") == "stop"
    assert normalize_query("s\u2060t\u2060o\u2060p") == "stop"
    assert normalize_query("s\ufefft\ufeffo\ufeffp") == "stop"
    # Non-policy words are unaffected (the removal makes the real word).
    assert normalize_query("I filed the t\u200ba\u200bx form") == "I filed the tax form"
