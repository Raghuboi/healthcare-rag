"""Typed, content-free operational failure taxonomy.

The application boundary translates *known* dependency failures into these
typed errors so the service can abstain with a stable reason code. Messages
never carry raw payloads, queries, evidence, or secrets; unexpected defects
(``RuntimeError``, ``TypeError``) are not subclasses and always propagate.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from healthcare_rag.domain.reasons import ReasonCode


class HealthcareRagError(Exception):
    """Base class for expected, typed operational failures."""


class OperationalError(HealthcareRagError):
    """Typed failures the service maps to a user-visible abstention."""


class CorpusUnavailable(OperationalError):
    """The local monograph corpus is missing, unreadable, or malformed."""

    reason_code: ClassVar[Literal[ReasonCode.RETRIEVAL_UNAVAILABLE]] = (
        ReasonCode.RETRIEVAL_UNAVAILABLE
    )


class RetrievalUnavailable(OperationalError):
    """The evidence dependency is unavailable or returned an invalid result."""

    reason_code: ClassVar[Literal[ReasonCode.RETRIEVAL_UNAVAILABLE]] = (
        ReasonCode.RETRIEVAL_UNAVAILABLE
    )


class RerankerUnavailable(RetrievalUnavailable):
    """The optional reranker could not load or score its bounded candidates."""


class GenerationUnavailable(OperationalError):
    """The generation dependency is unavailable."""

    reason_code: ClassVar[Literal[ReasonCode.GENERATION_UNAVAILABLE]] = (
        ReasonCode.GENERATION_UNAVAILABLE
    )


class GenerationTimedOut(GenerationUnavailable):
    """The provider exceeded the request time budget."""


class GenerationRateLimited(GenerationUnavailable):
    """The provider rate-limited the request."""


class ProviderAuthenticationError(GenerationUnavailable):
    """The provider rejected the configured credentials or permission."""


class ModelOutputInvalid(OperationalError):
    """The provider returned output that failed parsing or finish guards."""

    reason_code: ClassVar[Literal[ReasonCode.INVALID_MODEL_OUTPUT]] = (
        ReasonCode.INVALID_MODEL_OUTPUT
    )


class StoreUnavailable(HealthcareRagError):
    """The conversation store is unavailable.

    History persistence failures are log-only and never change the
    user-visible outcome, so this error carries no reason-code metadata.
    """

    reason_code: ClassVar[ReasonCode | None] = None
