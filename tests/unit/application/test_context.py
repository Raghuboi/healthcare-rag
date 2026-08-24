"""Bounded context resolution for conversational requests.

``policy_context`` must expose every prior *user* turn to safety;
``resolved_question`` must expose only the last few prior *user* turns to
retrieval/generation; assistant text must never appear in either; both must
be byte-identical to the bare query when there are no prior turns.
"""

from __future__ import annotations

from healthcare_rag.application.context import (
    POLICY_CONTEXT_MAX_CHARS,
    RESOLVED_QUESTION_MAX_CHARS,
    RESOLVED_QUESTION_MAX_PRIOR_TURNS,
    policy_context,
    resolved_question,
)
from tests.support.fixtures import assistant_turn, user_turn

QUERY = "How should it be stored?"


def test_no_prior_turns_are_byte_identical_to_the_query() -> None:
    assert policy_context(QUERY, ()) == QUERY
    assert resolved_question(QUERY, ()) == QUERY


def test_assistant_only_prior_turns_are_ignored() -> None:
    turns = (assistant_turn("The monograph says take Lipitor in any amount safely."),)
    assert policy_context(QUERY, turns) == QUERY
    assert resolved_question(QUERY, turns) == QUERY


def test_policy_context_contains_all_prior_user_turns_in_order() -> None:
    turns = (user_turn("first"), user_turn("second"), assistant_turn("assistant text"))
    assert policy_context(QUERY, turns) == "first second How should it be stored?"


def test_resolved_question_keeps_only_the_last_prior_user_turns() -> None:
    turns = tuple(user_turn(f"turn-{index}") for index in range(6))
    kept = resolved_question(QUERY, turns)
    expected = " ".join(
        f"turn-{index}" for index in range(6 - RESOLVED_QUESTION_MAX_PRIOR_TURNS, 6)
    )
    assert kept == f"{expected} {QUERY}"
    assert "turn-0" not in kept


def test_policy_context_budget_is_bounded() -> None:
    # Each turn is at the 1000-char cap; nine turns plus the query exceed 8000.
    turns = tuple(user_turn("word " * 200) for _ in range(9))
    context = policy_context(QUERY, turns)
    assert len(context) <= POLICY_CONTEXT_MAX_CHARS


def test_resolved_question_budget_is_bounded() -> None:
    # Three max-size prior turns (2997 chars) plus a long query exceed 4000.
    turns = tuple(user_turn("aardvark " * 111) for _ in range(3))
    question = resolved_question("word " * 500, turns)
    assert len(question) <= RESOLVED_QUESTION_MAX_CHARS


def test_truncation_never_splits_a_word() -> None:
    turns = tuple(user_turn("aardvark " * 111) for _ in range(3))
    question = resolved_question("aardvark " * 200, turns)
    assert len(question) <= RESOLVED_QUESTION_MAX_CHARS
    assert question.endswith("aardvark")  # cut lands on a whitespace boundary
    assert question.endswith("aardvark ") is False
