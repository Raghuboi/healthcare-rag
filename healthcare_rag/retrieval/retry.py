"""Bounded transient-retry budget shared by the retrieval adapters."""

from __future__ import annotations

import math

from pydantic import Field, field_validator, model_validator

from healthcare_rag.domain.strict import StrictModel


class RetryBudget(StrictModel):
    """At most two attempts with short bounded jittered backoff."""

    max_attempts: int = Field(default=2, ge=1, le=5)
    base_delay_seconds: float = Field(default=0.2, gt=0, le=5.0)
    max_delay_seconds: float = Field(default=1.0, gt=0, le=10.0)

    @field_validator("base_delay_seconds", "max_delay_seconds")
    @classmethod
    def _finite_delays(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("retry delays must be finite")
        return value

    @model_validator(mode="after")
    def _ordered_delays(self) -> RetryBudget:
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("retry max_delay_seconds must be >= base_delay_seconds")
        return self
