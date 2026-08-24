"""Request budgets and retry bounds configuration.

The config is strict and bounded; a missing file yields documented
defaults, an invalid file fails closed with ValueError. There is no
degraded retrieval profile: a failed semantic dependency produces a typed
non-answer, never a switch to a different retrieval product.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.degradation import (
    load_degradation_config,
)
from tests.support.paths import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "configs" / "retrieval" / "degradation.yaml"


def test_checkout_config_loads_and_matches_documented_defaults() -> None:
    config = load_degradation_config(CONFIG_PATH)
    assert config.kind == "degradation-config-v1"
    # Stage budgets fit inside the total budget (SDK timeout < stage <= total).
    assert config.policy_budget_seconds == 3.0
    assert config.retrieval_budget_seconds == 10.0
    assert config.generation_budget_seconds == 10.0
    assert config.request_budget_seconds == 20.0
    assert config.retry.max_attempts == 2
    assert config.retry.max_delay_seconds == 1.0


def test_stage_budget_may_not_exceed_the_total_budget() -> None:
    from healthcare_rag.adapters.retrieval.degradation import DegradationConfig

    with pytest.raises(ValueError, match="must not exceed"):
        DegradationConfig(retrieval_budget_seconds=30.0, request_budget_seconds=20.0)


def test_invalid_yaml_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "degradation.yaml"
    broken.write_text("kind: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_degradation_config(broken)


def test_config_is_content_free_by_construction() -> None:
    config = load_degradation_config(CONFIG_PATH)
    serialized = config.model_dump(mode="json")
    for marker in ("How should", "tablet", "Lipitor"):
        assert marker not in str(serialized)
