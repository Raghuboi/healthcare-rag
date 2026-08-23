"""F015 degradation configuration: budgets, retry bounds, degraded profile.

The config is strict and bounded; a missing file yields documented
defaults, an invalid file fails closed with ValueError.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_rag.adapters.retrieval.degradation import (
    DEFAULT_DEGRADED_PROFILE,
    DEFAULT_REQUEST_BUDGET_SECONDS,
    DegradationConfig,
    RetryBudget,
    load_degradation_config,
)
from tests.support.paths import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "configs" / "retrieval" / "degradation.yaml"


def test_builtin_defaults_when_no_config_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "healthcare_rag.adapters.retrieval.degradation.resolve_degradation_config_path",
        lambda: None,
    )
    config = load_degradation_config()
    assert config.request_budget_seconds == DEFAULT_REQUEST_BUDGET_SECONDS
    assert config.degraded_profile == DEFAULT_DEGRADED_PROFILE
    assert config.retry.max_attempts == 3
    assert config.retry.base_delay_seconds == 0.2
    assert config.retry.max_delay_seconds == 1.0


def test_explicit_missing_path_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unreadable or invalid YAML"):
        load_degradation_config(tmp_path / "missing.yaml")


def test_checkout_config_loads_and_matches_documented_defaults() -> None:
    config = load_degradation_config(CONFIG_PATH)
    assert config.kind == "degradation-config-v1"
    assert config.request_budget_seconds == 90.0
    assert config.degraded_profile == "lexical-baseline-v1"
    assert config.retry.max_attempts == 3
    assert config.retry.max_delay_seconds == 1.0


def test_invalid_yaml_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "degradation.yaml"
    broken.write_text("kind: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_degradation_config(broken)


def test_non_mapping_config_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "degradation.yaml"
    broken.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_degradation_config(broken)


def test_unknown_degraded_profile_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "degradation.yaml"
    broken.write_text(
        "schema_version: 1\nkind: degradation-config-v1\ndegraded_profile: no-such-profile-v9\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a known retrieval profile"):
        load_degradation_config(broken)


def test_retry_budget_rejects_max_below_base() -> None:
    with pytest.raises(ValueError, match="max_delay_seconds"):
        RetryBudget(base_delay_seconds=2.0, max_delay_seconds=1.0)


def test_budget_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="request_budget_seconds"):
        DegradationConfig(request_budget_seconds=0.0)


def test_config_is_content_free_by_construction() -> None:
    config = load_degradation_config(CONFIG_PATH)
    serialized = config.model_dump(mode="json")
    for marker in ("How should", "tablet", "Lipitor"):
        assert marker not in str(serialized)
