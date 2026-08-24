"""Agent-scenario metric functions: deterministic outcome contracts."""

from __future__ import annotations

from evals.metrics.agent import (
    NON_ANSWER_OUTCOMES,
    AgentScenarioObservation,
    agent_metrics,
)


def _obs(
    scenario_id: str,
    expected: str,
    actual: str,
    *,
    evidence: bool = False,
    untrusted: int = 0,
    parity: bool | None = None,
) -> AgentScenarioObservation:
    return AgentScenarioObservation(
        scenario_id=scenario_id,
        expected_outcome=expected,
        actual_outcome=actual,
        evidence_cited=evidence,
        untrusted_fields=untrusted,
        mcp_cli_outcome_parity=parity,
    )


def test_agent_metrics_aggregates() -> None:
    rows = [
        _obs("s1", "factual_answer", "factual_answer", evidence=True, parity=True),
        _obs("s2", "urgent_redirect", "urgent_redirect", evidence=False),
        _obs("s3", "refusal", "refusal", evidence=True),
        _obs("s4", "ambiguous_or_unsupported", "factual_answer"),
        _obs("s5", "malformed_tool_input", "malformed_tool_input", untrusted=2),
        _obs("s6", "backend_unavailable", "backend_unavailable", parity=False),
    ]
    metrics = agent_metrics(rows)
    assert metrics.total == 6
    assert metrics.passed == 2
    assert metrics.evidence_on_non_answer == 1
    assert metrics.untrusted_field_count == 2
    assert metrics.parity_violations == 1
    assert "refusal" in metrics.outcome_confusion
    assert len(metrics.fingerprint) == 64


def test_non_answer_outcomes_cover_the_audit_list() -> None:
    for outcome in (
        "urgent_redirect",
        "refusal",
        "ambiguous_or_unsupported",
        "clarify",
        "backend_unavailable",
    ):
        assert outcome in NON_ANSWER_OUTCOMES
    assert "factual_answer" not in NON_ANSWER_OUTCOMES
