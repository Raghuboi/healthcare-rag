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


class EmbeddingUnavailable(RetrievalUnavailable):
    """The embedding stage failed after bounded transient retries.

    A subclass of :class:`RetrievalUnavailable`: the query path maps the
    embedding service failure to the same user-visible abstention, while the
    failure class stays distinct for diagnostics and the failure matrix.
    """


class StaleIndexUnavailable(RetrievalUnavailable):
    """The live index disagrees with the pinned manifest (count/fingerprint).

    Raised at the retrieval port boundary when a stale or schema-mismatched
    collection is detected; the application abstains with
    ``retrieval_unavailable`` instead of serving a stale index.
    """


class SemanticSafetyUnavailable(OperationalError):
    """The semantic safety stage is unavailable and can never authorize.

    Safety failure is the lowest authority: the service abstains with
    :attr:`reason_code` (``insufficient_evidence``) and never answers — a
    query whose safety cannot be confirmed is never served. The reason code
    is the closed user-visible vocabulary; the typed class carries the
    stage for diagnostics.
    """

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
