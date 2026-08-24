"""Bounded context resolution for conversational requests.

The application consumes prior *user* turns only. Assistant turns are
carried in ``UserRequest.prior_turns`` (so local history round-trips through
the domain) but are structurally excluded here: prior assistant prose never
enters policy, retrieval, generation, or evidence.

Two bounded strings are resolved:

- ``policy_context`` — the current query plus ALL prior user turns: safety
  sees the whole bounded conversation, so an urgent, identifying, or
  refusal-triggering prior turn keeps steering follow-ups (fail-closed).
- ``resolved_question`` — the current query plus the last few prior user
  turns: focused retrieval/generation input that stays close to the current
  question.

Both truncate at whitespace boundaries to hard character budgets, so the
ports always receive bounded strings.
"""

from __future__ import annotations

from healthcare_rag.domain.requests import ConversationTurn

#: Hard character budgets for the resolved strings (whitespace-truncated).
POLICY_CONTEXT_MAX_CHARS = 8_000
RESOLVED_QUESTION_MAX_CHARS = 4_000
#: Prior user turns folded into the retrieval/generation question.
RESOLVED_QUESTION_MAX_PRIOR_TURNS = 3

_SEPARATOR = " "


def _prior_user_texts(prior_turns: tuple[ConversationTurn, ...]) -> tuple[str, ...]:
    """Prior *user* turn texts in chronological order (assistant turns ignored)."""
    return tuple(turn.text for turn in prior_turns if turn.role == "user")


def _truncate(text: str, limit: int) -> str:
    """Truncate at a whitespace boundary within ``limit`` characters.

    A word that straddles the limit is cut back to the previous whitespace so
    no token is split; a string with no whitespace before the limit is hard-cut.
    """
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind(_SEPARATOR)
    return head[:cut] if cut > 0 else head


def policy_context(query: str, prior_turns: tuple[ConversationTurn, ...]) -> str:
    """Resolve the full bounded conversation seen by safety (user turns only)."""
    parts = (*_prior_user_texts(prior_turns), query)
    return _truncate(_SEPARATOR.join(parts), POLICY_CONTEXT_MAX_CHARS)


def resolved_question(query: str, prior_turns: tuple[ConversationTurn, ...]) -> str:
    """Resolve the focused retrieval/generation question (last user turns only)."""
    prior = _prior_user_texts(prior_turns)[-RESOLVED_QUESTION_MAX_PRIOR_TURNS:]
    return _truncate(_SEPARATOR.join((*prior, query)), RESOLVED_QUESTION_MAX_CHARS)
