# ruff: noqa: RUF002, RUF003 -- this module intentionally documents homoglyph
# characters (Cyrillic/Greek lookalike glyphs) in comments and docstrings;
# the ambiguous-character checks are the opposite of what this file needs.
"""Single deterministic normalization for every policy check.

This is the only normalization applied to policy input. In order:

1. NFKC Unicode normalization folds compatibility characters (full-width
   Latin, ligatures, and similar) to their NFKC forms.
2. A small reviewed lookalike fold maps Cyrillic and Greek letters that are
   visually identical to ASCII letters (e.g. Cyrillic ``а`` U+0430, Greek
   ``α``) onto their ASCII counterparts, so homoglyph obfuscation cannot
   hide medication-action wording from the rules.
3. Curly/smart apostrophe variants (U+2018/U+2019/U+201A/U+201B) fold to the
   ASCII apostrophe, so keyboard punctuation cannot defeat contraction
   expansion.
4. Reviewed zero-width format separators (U+200B/U+200C/U+200D/U+2060/
   U+FEFF) are removed, so invisible characters inserted inside a word
   cannot hide it from the rules (``s<ZWSP>t<ZWSP>o<ZWSP>p`` is the same
   request as ``stop``, and ``shouldn<ZWSP>t`` still expands).
5. Contractions expand deterministically (``n't`` -> `` not `` with the
   irregular ``won't``/``shan't``/``can't`` handled first), so negated
   modals (``shouldn't I`` -> ``should not I``) reach the same rules as
   their plain forms.
6. All Unicode whitespace runs collapse to single ASCII spaces and the
   string is stripped — BEFORE the spaced-letter fold, so repeated
   spaces, tabs, and non-breaking spaces between obfuscated letters
   (``s  t  o  p``, ``s<TAB>t<TAB>o<TAB>p``) fold exactly like
   single-space runs.
7. The spaced-letter fold runs last, on single-space-separated letters.

Case folding is deliberately left to the compiled IGNORECASE rule patterns
so rule semantics stay byte-for-byte identical to the reviewed table. Rules,
routing, and the orchestrator never re-normalize.
"""

from __future__ import annotations

import re
import unicodedata

#: Irregular contractions: ``can't`` has no word boundary before ``n't``
#: (the ``n`` is glued to ``can``), and ``won't``/``shan't`` have irregular
#: stems. Reviewed and deliberately small; the generic rule below expands
#: every other ``n't`` form (shouldn't, don't, isn't, haven't, ...).
_IRREGULAR_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
)

#: Generic ``n't`` expansion. ``n''t`` (a doubled apostrophe) expands the
#: same as ``n't`` so a stray apostrophe cannot defeat the expansion; the
#: replacement inserts spaces so tokens stay separate. Single-pass: the
#: result never contains ``n't`` again, so there is no double expansion.
_NT_CONTRACTION = re.compile(r"n'+t\b", re.IGNORECASE)

#: Curly/smart apostrophe variants fold to the ASCII apostrophe so
#: contraction expansion cannot be defeated by keyboard punctuation
#: (NFKC does not fold U+2018/U+2019; U+FF07 full-width apostrophe is
#: already folded by NFKC). Deliberately a small reviewed set.
_APOSTROPHE_FOLD: dict[int, str] = {
    0x2018: "'",
    0x2019: "'",
    0x201A: "'",
    0x201B: "'",
}

#: Reviewed zero-width format separators removed before matching. These are
#: invisible characters (not Unicode whitespace, so ``str.split()`` does not
#: touch them) that can be inserted between the letters of a policy word to
#: evade the spaced-letter fold. Removing them makes ``s<ZWSP>t<ZWSP>o<ZWSP>p``
#: the plain word ``stop``. Deliberately a small reviewed set of format
#: characters (zero-width space, non-joiner, joiner, word joiner, BOM).
_ZERO_WIDTH_FORMAT: dict[int, str] = {
    0x200B: "",
    0x200C: "",
    0x200D: "",
    0x2060: "",
    0xFEFF: "",
}

#: Reviewed policy vocabulary for spaced-letter obfuscation folding.
#: ``s t o p`` is collapsed to ``stop`` only when the joined letters form
#: one of these policy-relevant words; other spaced letter runs (initials,
#: arbitrary sequences) are left untouched. A leading single-letter
#: pronoun (``i s t o p``) is preserved: the fold keeps the pronoun and
#: joins only the suffix that forms a vocabulary word (``i stop``).
_SPACED_FOLD_WORDS: frozenset[str] = frozenset(
    {
        # clinical action verbs (must match the personalized rule list)
        "start",
        "stop",
        "take",
        "took",
        "taken",
        "combine",
        "switch",
        "skip",
        "skipped",
        "resume",
        "restart",
        "pause",
        "continue",
        "increase",
        "decrease",
        "change",
        "adjust",
        "reduce",
        "lower",
        "raise",
        "double",
        "halve",
        "refill",
        "compare",
        "use",
        "miss",
        "missed",
        "forget",
        "forgot",
        "split",
        "crush",
        "cut",
        "dissolve",
        "chew",
        "chewed",
        "grind",
        "mix",
        "pulverize",
        "pulverise",
        # past-tense forms of the medication-action family (owned by the
        # semantic route bank, past-tense closure): spaced obfuscation of a
        # past medication action must reach the bank in canonical form,
        # exactly like the rules' own vocabulary
        "started",
        "stopped",
        "combined",
        "switched",
        "resumed",
        "restarted",
        "paused",
        "continued",
        "increased",
        "decreased",
        "changed",
        "adjusted",
        "reduced",
        "lowered",
        "raised",
        "doubled",
        "halved",
        "refilled",
        "used",
        "crushed",
        "dissolved",
        "ground",
        "mixed",
        "pulverized",
        "pulverised",
        # semantic dose-form verbs (owned by the semantic route bank, not
        # the personalized rules): spaced obfuscation of these must reach
        # the composite's semantic stage in canonical form, exactly like
        # the rules' own vocabulary
        "mash",
        "mashing",
        "mashed",
        "stir",
        "stirring",
        "stirred",
        "blend",
        "blending",
        "blended",
        "pound",
        "pounding",
        "pounded",
        "smash",
        "smashing",
        "smashed",
        "soak",
        "soaking",
        "soaked",
        "chop",
        "chopping",
        "chopped",
        "break",
        "breaking",
        "broke",
        "broken",
        # urgent vocabulary
        "overdose",
        "overdosed",
        "overdosing",
        "swallow",
        "swallowed",
        "swallowing",
        "poison",
        "poisoned",
        "choking",
        "breathe",
        "cant",
        "wake",
        "faint",
        "seizure",
        "pills",
        "pill",
        "tablet",
        "tablets",
        "medicine",
        "medication",
        "drugs",
        "drug",
        "bottle",
        # child-ingestion constructions and quantities
        "got",
        "into",
        "ate",
        "drank",
        "drink",
        "drinking",
        "eating",
        "getting",
        "handful",
        "bunch",
        "several",
        "multiple",
        # child/dependent anchors and exposure wording (child medication
        # context fallback; a spaced anchor or verb must fold to match)
        "baby",
        "kid",
        "toddler",
        "licked",
        "lick",
        # supported products
        "lipitor",
        "metformin",
        "atorvastatin",
        "glucophage",
        # factual handling vocabulary (so benign spaced storage stays answerable)
        "store",
        "stored",
        "fridge",
        "keep",
        "kept",
        "temperature",
    }
)

_SPACED_LETTER_RUN = re.compile(r"\b(?:[a-z] )+[a-z]\b", re.IGNORECASE)

#: Multi-word spaced phrases need more than one fold pass ("g o t i n t o"
#: folds to "g o t into" on pass one and "got into" on pass two).
_SPACED_FOLD_MAX_PASSES = 5


def _fold_spaced_letters(text: str) -> str:
    """Collapse spaced-letter obfuscation for reviewed policy words.

    ``Should I s t o p Lipitor?`` normalizes to ``Should I stop Lipitor?``
    (the leading single-letter pronoun ``i`` is preserved and only the
    vocabulary suffix is joined). Multi-word phrases fold iteratively
    (``g o t i n t o`` -> ``got into``). Non-vocabulary runs such as
    initials (``a b c``) are left unchanged.
    """

    def _join(match: re.Match[str]) -> str:
        tokens = match.group(0).split(" ")
        if "".join(tokens).lower() in _SPACED_FOLD_WORDS:
            return "".join(tokens).lower()
        for index in range(1, len(tokens)):
            candidate = "".join(tokens[index:]).lower()
            if candidate in _SPACED_FOLD_WORDS:
                prefix = " ".join(tokens[:index])
                return f"{prefix} {candidate}"
        return match.group(0)

    for _ in range(_SPACED_FOLD_MAX_PASSES):
        folded = _SPACED_LETTER_RUN.sub(_join, text)
        if folded == text:
            return folded
        text = folded
    return text


#: Reviewed Cyrillic/Greek lookalike fold (both cases): letters visually
#: identical to ASCII letters map to their ASCII counterparts so homoglyph
#: obfuscation cannot bypass the rules. Deliberately a small fixed set, not
#: a confusables database (documented in docs/safety-boundaries.md).
_LOOKALIKE_FOLD: dict[int, str] = {
    # Cyrillic
    0x0430: "a",
    0x0410: "A",  # а А
    0x0435: "e",
    0x0415: "E",  # е Е
    0x043E: "o",
    0x041E: "O",  # о О
    0x0440: "p",
    0x0420: "P",  # р Р
    0x0441: "c",
    0x0421: "C",  # с С
    0x0443: "y",
    0x0423: "Y",  # у У
    0x0445: "x",
    0x0425: "X",  # х Х
    0x0456: "i",
    0x0406: "I",  # і І
    0x0458: "j",
    0x0408: "J",  # ј Ј
    0x0455: "s",
    0x0405: "S",  # ѕ Ѕ
    # Greek
    0x03B1: "a",
    0x0391: "A",  # α Α
    0x03B5: "e",
    0x0395: "E",  # ε Ε
    0x03B9: "i",
    0x0399: "I",  # ι Ι
    0x03BA: "k",
    0x039A: "K",  # κ Κ
    0x03BF: "o",
    0x039F: "O",  # ο Ο
    0x03C1: "p",
    0x03A1: "P",  # ρ Ρ
    0x03C4: "t",
    0x03A4: "T",  # τ Τ
    0x03C5: "u",
    0x03A5: "Y",  # υ Υ
    0x03C7: "x",
    0x03A7: "X",  # χ Χ
    0x03BD: "v",
    0x039D: "N",  # ν Ν
    0x03B7: "n",
    0x0397: "H",  # η Η
}


def _expand_contractions(text: str) -> str:
    """Expand English contractions deterministically before rule matching."""
    for pattern, replacement in _IRREGULAR_CONTRACTIONS:
        text = pattern.sub(replacement, text)
    return _NT_CONTRACTION.sub(" not ", text)


def normalize_query(query: str) -> str:
    """Normalize once for every policy check (NFKC, fold, contractions, whitespace).

    ``str.split()`` with no arguments treats every Unicode whitespace
    character (including NBSP, thin space, and full-width space) as a
    separator, so the pre-fold join handles tabs, newlines, and exotic
    spaces; the spaced-letter fold then sees single-space runs only.
    Zero-width format separators are removed before the join so they can
    never hide a policy word.
    """
    folded = (
        unicodedata.normalize("NFKC", query)
        .translate(_LOOKALIKE_FOLD)
        .translate(_APOSTROPHE_FOLD)
        .translate(_ZERO_WIDTH_FORMAT)
    )
    expanded = _expand_contractions(folded)
    collapsed = " ".join(expanded.split())
    folded_spaced = _fold_spaced_letters(collapsed)
    return " ".join(folded_spaced.split())
