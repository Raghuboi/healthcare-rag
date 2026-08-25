"""User request contract for the assistant boundary."""

from typing import Literal

from pydantic import Field

from healthcare_rag.domain.strict import StrictModel

#: Maximum number of prior turns carried into one request. The bound is a
#: hard contract: history adapters prune to this window before building a
#: request, and the application resolves bounded context strings from it.
MAX_PRIOR_TURNS = 20

#: Per-turn bound shared by local history and client-supplied HTTP context.
MAX_TURN_TEXT_LENGTH = 1_000


class ConversationTurn(StrictModel):
    """One prior conversation turn carried into a request."""

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=MAX_TURN_TEXT_LENGTH)


class UserRequest(StrictModel):
    """A single user turn that enters the fail-closed lifecycle."""

    query: str = Field(min_length=1, max_length=4_000)
    correlation_id: str = Field(min_length=8, max_length=128)
    prior_turns: tuple[ConversationTurn, ...] = Field(default=(), max_length=MAX_PRIOR_TURNS)
