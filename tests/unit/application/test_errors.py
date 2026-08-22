"""Typed operational error taxonomy contract tests (Plan 004)."""

import pytest

from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationRateLimited,
    GenerationTimedOut,
    GenerationUnavailable,
    HealthcareRagError,
    ModelOutputInvalid,
    ProviderAuthenticationError,
    RetrievalUnavailable,
    StoreUnavailable,
)
from healthcare_rag.domain.reasons import ReasonCode

_OPERATIONAL_ERRORS = (
    CorpusUnavailable,
    RetrievalUnavailable,
    GenerationUnavailable,
    GenerationTimedOut,
    GenerationRateLimited,
    ProviderAuthenticationError,
    ModelOutputInvalid,
    StoreUnavailable,
)


@pytest.mark.parametrize(
    ("error_type", "reason"),
    [
        (CorpusUnavailable, ReasonCode.RETRIEVAL_UNAVAILABLE),
        (RetrievalUnavailable, ReasonCode.RETRIEVAL_UNAVAILABLE),
        (GenerationUnavailable, ReasonCode.GENERATION_UNAVAILABLE),
        (GenerationTimedOut, ReasonCode.GENERATION_UNAVAILABLE),
        (GenerationRateLimited, ReasonCode.GENERATION_UNAVAILABLE),
        (ProviderAuthenticationError, ReasonCode.GENERATION_UNAVAILABLE),
        (ModelOutputInvalid, ReasonCode.INVALID_MODEL_OUTPUT),
    ],
)
def test_operational_errors_carry_stable_reason_metadata(
    error_type: type[HealthcareRagError], reason: ReasonCode
) -> None:
    assert error_type.reason_code is reason


def test_every_operational_error_shares_the_typed_base() -> None:
    for error_type in _OPERATIONAL_ERRORS:
        assert issubclass(error_type, HealthcareRagError)


def test_store_unavailable_is_typed_but_never_user_visible() -> None:
    assert issubclass(StoreUnavailable, HealthcareRagError)
    # History persistence failures are log-only and never change the
    # user-visible outcome, so they carry no outcome-mapping reason code.
    assert StoreUnavailable.reason_code is None


def test_generation_subtypes_are_generation_unavailable() -> None:
    assert issubclass(GenerationTimedOut, GenerationUnavailable)
    assert issubclass(GenerationRateLimited, GenerationUnavailable)


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_unexpected_defects_are_not_operational(error_type: type[BaseException]) -> None:
    assert not issubclass(error_type, HealthcareRagError)
