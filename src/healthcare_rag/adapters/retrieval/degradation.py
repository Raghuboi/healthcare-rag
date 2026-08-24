"""Degradation configuration: budgets, retry bounds, and the degraded profile.

Stage-specific resilience needs bounded numbers, and those numbers must be
reviewable configuration, not scattered literals. This module owns the
:class:`DegradationConfig` contract and its loader (``configs/retrieval/degradation.yaml``
in the checkout, or ``DEGRADATION_CONFIG`` when set):

- ``policy_budget_seconds`` / ``retrieval_budget_seconds`` /
  ``generation_budget_seconds`` — per-stage time budgets applied by
  :class:`healthcare_rag.application.service.RagApplicationService`
  (``asyncio.timeout`` per stage); an expired stage abstains with the typed
  error of that stage;
- ``request_budget_seconds`` — the total per-request time budget applied by
  the same service around the whole pipeline; no request waits longer than
  this, so connect/read retry chains can never stack into an unbounded
  wait;
- ``retry`` — the bounded transient-retry budget (attempts, jittered
  exponential backoff caps) used by the retrieval adapter for *idempotent,
  transient* failures only (never schema, auth, or malformed-output
  failures). At most two attempts per dependency: the budget is a cap on
  total attempts, never a nested retry stack.

There is deliberately no degraded retrieval profile: the product has one
runtime (the semantic Weaviate path), and a failed semantic dependency
produces a typed non-answer — never a switch to a different retrieval
product.

The config is content-free (no queries, evidence, or secrets) and every
field is bounded and validated. When no config file exists the documented
built-in defaults apply; an unreadable or invalid file fails closed with
:class:`ValueError` so a misconfiguration is never silently ignored.
"""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path

import yaml
from pydantic import Field, TypeAdapter, ValidationError, field_validator, model_validator

from healthcare_rag.domain.strict import StrictModel

#: Default checkout location of the degradation configuration; packaged
#: runtimes set ``DEGRADATION_CONFIG`` explicitly (mirrors the reviewed
#: ``SAFETY_EXAMPLES_PATH`` convention).
_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "retrieval" / "degradation.yaml"
)

#: Built-in defaults applied when no config file is present. Stage budgets
#: sit above each stage's SDK call timeout (weaviate_timeout_seconds default
#: 8s < retrieval stage 10s) and the total budget bounds the whole request
#: below the warm hybrid query latency with headroom for bounded retries
#: (measured median 77-280 ms/query; the budget is an outer bound for
#: degraded stacks, sized so a dead dependency produces a typed abstention
#: in seconds, not a third of a demo).
DEFAULT_POLICY_BUDGET_SECONDS = 3.0
DEFAULT_RETRIEVAL_BUDGET_SECONDS = 10.0
DEFAULT_GENERATION_BUDGET_SECONDS = 10.0
DEFAULT_REQUEST_BUDGET_SECONDS = 20.0
DEFAULT_RETRY_MAX_ATTEMPTS = 2
DEFAULT_RETRY_BASE_DELAY_SECONDS = 0.2
DEFAULT_RETRY_MAX_DELAY_SECONDS = 1.0


class RetryBudget(StrictModel):
    """Bounded, jittered backoff for transient failures only."""

    max_attempts: int = Field(default=DEFAULT_RETRY_MAX_ATTEMPTS, ge=1, le=5)
    base_delay_seconds: float = Field(default=DEFAULT_RETRY_BASE_DELAY_SECONDS, gt=0, le=5.0)
    max_delay_seconds: float = Field(default=DEFAULT_RETRY_MAX_DELAY_SECONDS, gt=0, le=10.0)

    @field_validator("base_delay_seconds", "max_delay_seconds")
    @classmethod
    def _finite_delays(cls, value: float) -> float:
        """Reject non-finite delays before they reach the backoff arithmetic."""
        import math

        if not math.isfinite(value):
            raise ValueError("retry delays must be finite")
        return value

    @model_validator(mode="after")
    def _delay_ordering(self) -> RetryBudget:
        """Reject a max delay below the base delay (the cap must be a cap)."""
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("retry max_delay_seconds must be >= base_delay_seconds")
        return self


class DegradationConfig(StrictModel):
    """Validated stage/total request budgets and retry bounds (no degraded profile).

    ``policy_budget_seconds`` / ``retrieval_budget_seconds`` /
    ``generation_budget_seconds`` bound each pipeline stage, and
    ``request_budget_seconds`` bounds the whole request. The invariant
    ``stage budget <= total budget`` is validated here so an invalid
    combination fails closed before any request runs.
    """

    schema_version: int = Field(default=1, ge=1, le=1)
    kind: str = "degradation-config-v1"
    policy_budget_seconds: float = Field(default=DEFAULT_POLICY_BUDGET_SECONDS, gt=0, le=600.0)
    retrieval_budget_seconds: float = Field(
        default=DEFAULT_RETRIEVAL_BUDGET_SECONDS, gt=0, le=600.0
    )
    generation_budget_seconds: float = Field(
        default=DEFAULT_GENERATION_BUDGET_SECONDS, gt=0, le=600.0
    )
    request_budget_seconds: float = Field(default=DEFAULT_REQUEST_BUDGET_SECONDS, gt=0, le=600.0)
    retry: RetryBudget = Field(default_factory=RetryBudget)

    @field_validator(
        "policy_budget_seconds",
        "retrieval_budget_seconds",
        "generation_budget_seconds",
        "request_budget_seconds",
    )
    @classmethod
    def _finite_budget(cls, value: float) -> float:
        """Reject non-finite budgets before they reach ``asyncio.timeout``."""
        import math

        if not math.isfinite(value):
            raise ValueError("budgets must be finite")
        return value

    @model_validator(mode="after")
    def _stage_budgets_within_total(self) -> DegradationConfig:
        """Require every stage budget to fit inside the total budget."""
        for name in ("policy", "retrieval", "generation"):
            stage = getattr(self, f"{name}_budget_seconds")
            if stage > self.request_budget_seconds:
                raise ValueError(
                    f"{name}_budget_seconds ({stage}) must not exceed "
                    f"request_budget_seconds ({self.request_budget_seconds})"
                )
        return self


DEGRADATION_ADAPTER: TypeAdapter[DegradationConfig] = TypeAdapter(DegradationConfig)


def _packaged_config() -> Path | None:
    """Resolve a packaged config resource (wheel ``force-include``), if any."""
    packaged = resources.files("healthcare_rag").joinpath(
        "configs", "retrieval", "degradation.yaml"
    )
    if packaged.is_file():
        return Path(str(packaged))
    return None


def resolve_degradation_config_path() -> Path | None:
    """Resolve the config path from ``DEGRADATION_CONFIG`` or the checkout default."""
    explicit = os.environ.get("DEGRADATION_CONFIG")
    if explicit:
        return Path(explicit)
    packaged = _packaged_config()
    if packaged is not None:
        return packaged
    if _DEFAULT_CONFIG_PATH.is_file():
        return _DEFAULT_CONFIG_PATH
    return None


def load_degradation_config(path: Path | None = None) -> DegradationConfig:
    """Load and strictly validate the degradation configuration.

    ``path=None`` resolves the config through
    :func:`resolve_degradation_config_path`; a missing file yields the
    documented built-in defaults, while an unreadable or invalid file
    raises :class:`ValueError` (fail closed — a misconfigured budget is
    never silently replaced by defaults).
    """
    resolved = path if path is not None else resolve_degradation_config_path()
    if resolved is None:
        return DegradationConfig()
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"degradation config is unreadable or invalid YAML: {resolved}") from error
    if not isinstance(payload, dict):
        raise ValueError("degradation config must be a mapping")
    try:
        return DEGRADATION_ADAPTER.validate_python(payload)
    except ValidationError as error:
        detail = error.errors()[0]["msg"] if error.errors() else "invalid configuration"
        raise ValueError(f"degradation config failed strict validation: {detail}") from error


__all__ = [
    "DEFAULT_GENERATION_BUDGET_SECONDS",
    "DEFAULT_POLICY_BUDGET_SECONDS",
    "DEFAULT_REQUEST_BUDGET_SECONDS",
    "DEFAULT_RETRIEVAL_BUDGET_SECONDS",
    "DegradationConfig",
    "RetryBudget",
    "load_degradation_config",
    "resolve_degradation_config_path",
]
