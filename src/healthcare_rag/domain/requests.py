"""User request contract for the assistant boundary."""

from typing import Literal

from pydantic import Field

from healthcare_rag.domain.strict import StrictModel

#: Maximum number of prior turns carried into one request. The bound is a
#: hard contract: history adapters prune to this window before building a
#: request, and the application resolves bounded context strings from it.
MAX_PRIOR_TURNS = 20


class ConversationTurn(StrictModel):
    """One prior conversation turn carried into a request.

    Assistant turns are carried so local history can round-trip through the
    domain, but the application layer never consumes assistant text
    (``application.context`` resolves prior *user* turns only): prior
    assistant prose can never enter policy, retrieval, generation, or
    evidence.
    """

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=1_000)


class UserRequest(StrictModel):
    """A single user turn that enters the fail-closed lifecycle.

    The query is the only untrusted free text; the correlation identifier is
    created by the process boundary and is safe to log. ``prior_turns``
    carries the bounded conversation window (oldest first, at most
    :data:`MAX_PRIOR_TURNS` turns); a fresh request has none.
    """

    query: str = Field(min_length=1, max_length=4_000)
    correlation_id: str = Field(min_length=8, max_length=128)
    prior_turns: tuple[ConversationTurn, ...] = Field(default=(), max_length=MAX_PRIOR_TURNS)
