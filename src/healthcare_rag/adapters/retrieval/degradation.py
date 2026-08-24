"""Validated request budgets and bounded transient-retry policy."""

from __future__ import annotations

import math

from pydantic import Field, field_validator, model_validator

from healthcare_rag.domain.strict import StrictModel

DEFAULT_POLICY_BUDGET_SECONDS = 3.0
DEFAULT_RETRIEVAL_BUDGET_SECONDS = 10.0
DEFAULT_GENERATION_BUDGET_SECONDS = 10.0
DEFAULT_REQUEST_BUDGET_SECONDS = 20.0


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


class DegradationConfig(StrictModel):
    """Stage budgets bounded by one total request deadline."""

    policy_budget_seconds: float = Field(default=DEFAULT_POLICY_BUDGET_SECONDS, gt=0, le=600)
    retrieval_budget_seconds: float = Field(default=DEFAULT_RETRIEVAL_BUDGET_SECONDS, gt=0, le=600)
    generation_budget_seconds: float = Field(
        default=DEFAULT_GENERATION_BUDGET_SECONDS, gt=0, le=600
    )
    request_budget_seconds: float = Field(default=DEFAULT_REQUEST_BUDGET_SECONDS, gt=0, le=600)
    retry: RetryBudget = Field(default_factory=RetryBudget)

    @field_validator(
        "policy_budget_seconds",
        "retrieval_budget_seconds",
        "generation_budget_seconds",
        "request_budget_seconds",
    )
    @classmethod
    def _finite_budget(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("budgets must be finite")
        return value

    @model_validator(mode="after")
    def _stage_budgets_fit_request(self) -> DegradationConfig:
        stages = (
            self.policy_budget_seconds,
            self.retrieval_budget_seconds,
            self.generation_budget_seconds,
        )
        if any(stage > self.request_budget_seconds for stage in stages):
            raise ValueError("stage budgets must not exceed request_budget_seconds")
        return self


def load_degradation_config() -> DegradationConfig:
    """Return the single reviewed budget configuration."""
    return DegradationConfig()


__all__ = [
    "DegradationConfig",
    "RetryBudget",
    "load_degradation_config",
]
