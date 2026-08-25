"""Typed, content-free operational failure taxonomy."""

from __future__ import annotations

from typing import ClassVar, Literal

from healthcare_rag.domain.outcomes import ReasonCode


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


class EmbeddingUnavailable(RetrievalUnavailable):
    """The embedding stage failed after bounded transient retries."""


class StaleIndexUnavailable(RetrievalUnavailable):
    """The live index disagrees with the pinned manifest (count/fingerprint)."""


class PolicyUnavailable(OperationalError):
    """The policy stage is unavailable and can never authorize."""

    reason_code: ClassVar[Literal[ReasonCode.INSUFFICIENT_EVIDENCE]] = (
        ReasonCode.INSUFFICIENT_EVIDENCE
    )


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
