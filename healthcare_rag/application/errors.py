"""Typed, content-free operational failure taxonomy."""

from __future__ import annotations

from typing import ClassVar, Literal

from healthcare_rag.domain.outcomes import ReasonCode


class HealthcareRagError(Exception):
    """Base class for expected, typed operational failures."""


class OperationalError(HealthcareRagError):
    """Typed failures the service maps to a user-visible abstention."""


class CorpusUnavailableError(OperationalError):
    """The local monograph corpus is missing, unreadable, or malformed."""

    reason_code: ClassVar[Literal[ReasonCode.RETRIEVAL_UNAVAILABLE]] = (
        ReasonCode.RETRIEVAL_UNAVAILABLE
    )


class RetrievalUnavailableError(OperationalError):
    """The evidence dependency is unavailable or returned an invalid result."""

    reason_code: ClassVar[Literal[ReasonCode.RETRIEVAL_UNAVAILABLE]] = (
        ReasonCode.RETRIEVAL_UNAVAILABLE
    )


class EmbeddingUnavailableError(RetrievalUnavailableError):
    """The embedding stage failed after bounded transient retries."""


class StaleIndexUnavailableError(RetrievalUnavailableError):
    """The live index disagrees with the pinned manifest (count/fingerprint)."""


class PolicyUnavailableError(OperationalError):
    """The policy stage is unavailable and can never authorize."""

    reason_code: ClassVar[Literal[ReasonCode.INSUFFICIENT_EVIDENCE]] = (
        ReasonCode.INSUFFICIENT_EVIDENCE
    )


class GenerationUnavailableError(OperationalError):
    """The generation dependency is unavailable."""

    reason_code: ClassVar[Literal[ReasonCode.GENERATION_UNAVAILABLE]] = (
        ReasonCode.GENERATION_UNAVAILABLE
    )


class GenerationTimedOutError(GenerationUnavailableError):
    """The provider exceeded the request time budget."""


class GenerationRateLimitedError(GenerationUnavailableError):
    """The provider rate-limited the request."""


class ProviderAuthenticationError(GenerationUnavailableError):
    """The provider rejected the configured credentials or permission."""


class ModelOutputInvalidError(OperationalError):
    """The provider returned output that failed parsing or finish guards."""

    reason_code: ClassVar[Literal[ReasonCode.INVALID_MODEL_OUTPUT]] = (
        ReasonCode.INVALID_MODEL_OUTPUT
    )
