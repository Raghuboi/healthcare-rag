"""Typed operational error taxonomy contract tests."""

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
)

_OPERATIONAL_ERRORS = (
    CorpusUnavailable,
    RetrievalUnavailable,
    GenerationUnavailable,
    GenerationTimedOut,
    GenerationRateLimited,
    ProviderAuthenticationError,
    ModelOutputInvalid,
)


def test_every_operational_error_shares_the_typed_base() -> None:
    for error_type in _OPERATIONAL_ERRORS:
        assert issubclass(error_type, HealthcareRagError)


def test_generation_subtypes_are_generation_unavailable() -> None:
    assert issubclass(GenerationTimedOut, GenerationUnavailable)
    assert issubclass(GenerationRateLimited, GenerationUnavailable)


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_unexpected_defects_are_not_operational(error_type: type[BaseException]) -> None:
    assert not issubclass(error_type, HealthcareRagError)
