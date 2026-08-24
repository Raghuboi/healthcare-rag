"""Shared test-data builders.

Plain functions (not pytest fixtures) for values that tests construct with
arguments. The ``request`` builder is deliberately a function: ``request``
is also a built-in pytest fixture name, so a fixture would shadow it.
"""

from __future__ import annotations

from healthcare_rag.domain.requests import ConversationTurn, UserRequest

DEFAULT_REQUEST_QUERY = "How should Lipitor be stored?"


def request(
    query: str = DEFAULT_REQUEST_QUERY,
    *,
    prior_turns: tuple[ConversationTurn, ...] = (),
) -> UserRequest:
    return UserRequest(query=query, correlation_id="test-correlation", prior_turns=prior_turns)


def user_turn(text: str) -> ConversationTurn:
    """One prior user turn for request construction."""
    return ConversationTurn(role="user", text=text)


def assistant_turn(text: str) -> ConversationTurn:
    """One prior assistant turn (carried but never consumed by the lifecycle)."""
    return ConversationTurn(role="assistant", text=text)
