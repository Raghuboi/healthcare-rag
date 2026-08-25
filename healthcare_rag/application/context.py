"""Bounded context resolution for conversational requests."""

from __future__ import annotations

from healthcare_rag.domain.models import ConversationTurn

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
    """Truncate at a whitespace boundary within ``limit`` characters."""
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
