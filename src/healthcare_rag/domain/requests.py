"""User request contract for the assistant boundary."""

from pydantic import Field

from healthcare_rag.domain.strict import StrictModel


class UserRequest(StrictModel):
    """A single user turn that enters the fail-closed lifecycle.

    The query is the only untrusted free text; the correlation identifier is
    created by the process boundary and is safe to log.
    """

    query: str = Field(min_length=1, max_length=4_000)
    correlation_id: str = Field(min_length=8, max_length=128)
